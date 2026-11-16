"""Target 5: the cubic coefficient k(u) of E <Phi(G + a u), u> = j a (1 + k a^2 + ...) at 8x8, recomputed
independently of `cubic_response` by the Gaussian-shift (Hermite) identity
  E <Phi(G + a u), u> = E[<Phi(G), u> exp(a g - a^2/2)],  g = <G, u>,
so j = E[<Phi, u> g] and j k = E[<Phi, u> He_3(g)] / 6, He_3 = g^3 - 3 g. u is drawn per sample (isotropy): rank one
u = x y^T, and flat u = O / sqrt(8) (O Haar orthogonal) for the other end of tau. Phi applied by a full SVD."""
import math
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/breakit2", 1)[0])
from tensor_engine.cubic_response import cubic_response  # noqa: E402
from tensor_engine.newton_schulz import newton_schulz_polynomial  # noqa: E402

rng = np.random.default_rng(2026)
m = n = 8
samples, chunk = 2_000_000, 50_000


def phi(g):
    u, s, vt = np.linalg.svd(g)
    t = s / np.linalg.norm(s, axis=1, keepdims=True)
    return (u * newton_schulz_polynomial(t)[:, None, :]) @ vt


def unit(kind, count):
    if kind == "rank one":
        x = rng.standard_normal((count, m, 1))
        y = rng.standard_normal((count, 1, n))
        u = x * y
    else:
        q, r = np.linalg.qr(rng.standard_normal((count, m, n)))
        u = q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]
    return u / np.linalg.norm(u, axis=(1, 2), keepdims=True)


for kind in ("rank one", "flat"):
    lin, cub = [], []
    for _ in range(samples // chunk):
        g = rng.standard_normal((chunk, m, n))
        u = unit(kind, chunk)
        proj = (g * u).sum((1, 2))
        inner = (phi(g) * u).sum((1, 2))
        lin.append(inner * proj)
        cub.append(inner * (proj ** 3 - 3 * proj) / 6)
    lin, cub = np.concatenate(lin), np.concatenate(cub)
    j, c = lin.mean(), cub.mean()
    k = c / j
    # delta-method SE of the ratio
    cov = np.cov(np.stack([lin, cub]))
    se = math.sqrt((cov[1, 1] / j ** 2 - 2 * c * cov[0, 1] / j ** 3 + c ** 2 * cov[0, 0] / j ** 4) / len(lin))
    print(f"{kind}: j = {j:.5f}, k = {k:.5f} +- {se:.5f}  (samples {len(lin)})", flush=True)

engine = cubic_response(newton_schulz_polynomial, 8, 8)
print(f"engine: alpha {engine.alpha:.5f}, beta {engine.beta:.5f} +- {engine.beta_se:.5f}, "
      f"k(rank one) {-engine.kappa(1.0):.5f}, k(flat tau=1/8) {-engine.kappa(1 / 8):.5f}, j {engine.j:.5f}, "
      f"noise {engine.noise:.5f}, nu {engine.nu:.5f}")
