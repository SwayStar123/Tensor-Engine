"""Check of Propositions O and B (forward_dense.md §2): for z_j = sqrt(n) (row j of a Haar Stiefel n x r frame) M,
K~ = M^T M, and phi_l(z) = sign(l . z) z_a:
  E phi_l(z_1) = c_n sqrt(2/pi) (K~ l)_a / sqrt(l^T K~ l)                                    (one row)
  E[phi_l'(z_2) | z_1] = c_(n-1) sqrt(n/(n-1)) sqrt(2/pi) ((K~ l')_a - (l'.z_1) z_1a / n) / sqrt(l'^T K~ l' - (l'.z_1)^2 / n)
by Monte Carlo over Haar frames at a small n, where the corrections are large."""
import math

import torch

import chain as C

torch.manual_seed(0)
n, r, samples = 12, 5, 2_000_000
m = torch.randn(r, r, dtype=torch.float64)
kt = m.T @ m
l1, l2 = torch.randn(r, dtype=torch.float64), torch.randn(r, dtype=torch.float64)
a = 2
u = torch.linalg.qr(torch.randn(samples, n, r, dtype=torch.float64)).Q[:, :2]      # two rows of each frame
u = u * torch.sign(torch.randn(samples, 1, r, dtype=torch.float64))                # QR's column signs: Haar
z1, z2 = (math.sqrt(n) * u[:, i] @ m for i in (0, 1))
phi1, phi2 = torch.sign(z1 @ l1) * z1[:, a], torch.sign(z2 @ l2) * z2[:, a]
gauss = math.sqrt(2 / math.pi) * (kt @ l1)[a] / (l1 @ kt @ l1).sqrt()
print(f"one row: MC {phi1.mean():.5f} +- {phi1.std() / samples ** 0.5:.5f}; c_n formula "
      f"{C.stiefel_factor(n) * gauss:.5f}; Gaussian value {gauss:.5f}")
t = z1 @ l2
cond = C.stiefel_factor(n - 1) * math.sqrt(n / (n - 1)) * math.sqrt(2 / math.pi) * (
    (kt @ l2)[a] - t * z1[:, a] / n) / (l2 @ kt @ l2 - t * t / n).sqrt()
exact = phi1 * cond
prod = phi1 * phi2
print(f"two rows: MC E[phi phi'] {prod.mean():.5f} +- {prod.std() / samples ** 0.5:.5f}; via the conditional formula "
      f"{exact.mean():.5f} +- {exact.std() / samples ** 0.5:.5f}; product of one-row means "
      f"{phi1.mean() * phi2.mean():.5f}")
