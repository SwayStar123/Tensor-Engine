"""P117 Theorem 4A/4B and eq. (55) predictions (P = 1, frozen stream, sigma_E = 1), by quadrature and Monte Carlo."""
import math
import numpy as np
import torch
from scipy import integrate
from scipy.stats import norm

torch.set_default_dtype(torch.float64)
F_ = torch.nn.functional
MU = math.sqrt(2 / math.pi)
silu = lambda q: q / (1 + np.exp(-q))
dsilu = lambda q: (1 / (1 + np.exp(-q))) * (1 + q * (1 - 1 / (1 + np.exp(-q))))
gauss = lambda f: integrate.quad(lambda q: f(q) * norm.pdf(q), -40, 40, limit=400)[0]

QA = gauss(lambda q: silu(q) ** 2)                      # E a^2 = E silu(q)^2 E u^2
A = 1 / math.pi                                         # E|a|
H = MU                                                  # h = mu sigma
L1 = MU * gauss(lambda q: abs(dsilu(q))) + 1 / math.sqrt(2 * math.pi)
L2 = gauss(lambda q: dsilu(q) ** 2) + QA + 2 * MU * gauss(lambda q: abs(dsilu(q) * silu(q)))


def K(gamma, b):
    return (b * A) ** 2 + 2 * b * A * math.sqrt(gamma) * H * MU ** 2 * L1 + gamma * H ** 2 * MU ** 2 * L1 ** 2


J = H ** 2 * L2


def phi(z):
    return torch.sqrt(F_.softplus(z))


def dphi(z):
    return torch.sigmoid(z) / (2 * phi(z))


def T_V(V, k, N, samples=4_000_000, bs=200_000, seed=0):
    """Eq. (22) by Monte Carlo; V = None gives eq. (32)'s T_inf."""
    gen = torch.Generator().manual_seed(seed)
    num = den = 0.0
    nums, dens = [], []
    for _ in range(samples // bs):
        z = torch.randn(bs, N, generator=gen)
        zs, _ = z.topk(k, dim=1)
        s, d = phi(zs), dphi(zs)
        if V is None:
            sg = torch.erf(s * math.sqrt(QA) / math.sqrt(2))      # E sign = 2 Phi(s sqrt QA) - 1
            n = d.sum(1) ** 2 * 0 + ((d * sg).sum(1) ** 2 - (d * sg).pow(2).sum(1))
        else:
            Z = torch.randn(bs, k, V, generator=gen) * math.sqrt(QA)
            b0 = torch.randn(bs, V, generator=gen)
            delta = torch.softmax(b0 + (s[..., None] * Z).sum(1), -1) - F_.one_hot(torch.zeros(bs, dtype=torch.long), V)
            sg = torch.sign((Z * delta[:, None, :]).sum(-1))
            n = (d * sg).sum(1) ** 2 - (d * sg).pow(2).sum(1)
        nums.append(n)
        dens.append((d * d).sum(1))
    n, dd = torch.cat(nums), torch.cat(dens)
    r = n.sum() / dd.sum()
    se = (n - r * dd).std() * math.sqrt(len(n)) / dd.sum()
    return (r / (k - 1)).item(), (se / (k - 1)).item()


if __name__ == "__main__":
    print(f"Q_a={QA:.6f} A={A:.6f} L1={L1:.6f} L2={L2:.6f} J={J:.6f}")
    for V in (2, 4, 8, None):
        t, se = T_V(V, 2, 4)
        print(f"T_V V={V}: {t:.5f} +- {se:.5f}; c1(P=1) by (55) = {MU**2 * L1**2 / L2 * t:.5f} +- {MU**2 * L1**2 / L2 * se:.5f}")
        for gamma in (1.0, 0.25):
            for name, b in (("muP", 1.0), ("equal", gamma)):
                print(f"   gamma={gamma} {name}: K={K(gamma, b):.5f} rho_lim={K(gamma, b) / (K(gamma, b) + J) * t:.5f}")
