"""F1: GaussianMatrix drops the fresh Gaussian part of W (x0 + c d) for c below sqrt(PINV_RTOL) ~ 3e-5 (relative)."""
import torch
from tensor_engine.tp.gaussian import GaussianMatrix

n = 4096
for c in (1e-3, 1e-4, 1e-5, 1e-6):
    gen = torch.Generator().manual_seed(0)
    x0 = torch.randn(n, 1, generator=gen, dtype=torch.float64)
    d = torch.randn(n, 1, generator=gen, dtype=torch.float64)
    gm = GaussianMatrix("W", n, n, 1.0, gen)
    y0, _ = gm.apply(x0, {})
    y1, _ = gm.apply(x0 + c * d, {})
    w = torch.randn(n, n, generator=gen, dtype=torch.float64) / n ** 0.5      # the finite-width matrix
    got = (y1 - y0).pow(2).mean().sqrt().item()
    expected = (w @ (c * d)).pow(2).mean().sqrt().item()
    print(f"c={c:g}  limit rms(W x1 - W x0)={got:.3e}  finite={expected:.3e}  ratio={got / expected:.3f}")
