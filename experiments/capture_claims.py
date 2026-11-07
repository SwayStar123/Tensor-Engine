"""Float64 checks of the external Muon capture follow-ups (docs/research/adam_clock_rule.md, sixth and seventh) that
`tests/test_capture.py` does not hold: attention nulls with and without per-token RMS spread, the gated-mean constants,
the causal attention bound, the depth counterexamples. Prints each quantity next to the source's value.

    python -m experiments.capture_claims
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import torch
from scipy import integrate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine.newton_schulz import newton_schulz_polynomial, orthogonalise


def _gauss(h) -> float:
    return integrate.quad(lambda z: h(z) * math.exp(-z * z / 2) / math.sqrt(2 * math.pi), -40, 40, limit=400)[0]


def _silu(z):
    return z / (1 + math.exp(-z))


def attention(n: int, seed: int, spread: float, q: float = 0.35, contexts: int = 2, tokens: int = 6, head: int = 16,
              rope: bool = False) -> tuple[list[float], float, float]:
    """Fresh-law kappa of Q, K, V's first Muon updates, own-batch kappa of K and |G_K v| / |G_K| for inputs
    sqrt(q n) v + z (z perp v) RMS-normalised per token, the fluctuation's scale uniform in [1 - spread, 1 + spread]."""
    torch.manual_seed(seed)
    v = torch.randn(n, dtype=torch.float64)
    v /= v.norm()

    def law(b):
        z = torch.randn(b, tokens, n, dtype=torch.float64)
        z = z - (z @ v)[..., None] * v
        scale = 1 - spread + 2 * spread * torch.rand(b, tokens, 1, dtype=torch.float64)
        h = math.sqrt(q * n) * v + z * math.sqrt((1 - q) * n / (n - 1)) * scale
        return h / h.pow(2).mean(-1, keepdim=True).sqrt()

    x = law(contexts)
    w = [(torch.randn(head, n, dtype=torch.float64) / math.sqrt(n)).requires_grad_() for _ in range(3)]
    qs, ks, vs = (x @ m.T for m in w)
    if rope:
        angle = torch.arange(tokens, dtype=torch.float64)[:, None] / 10000 ** (torch.arange(0, head, 2) / head)

        def rotate(t):
            a, b = t[..., 0::2], t[..., 1::2]
            return torch.stack([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], -1).flatten(-2)
        qs, ks = rotate(qs), rotate(ks)
    scores = (qs @ ks.transpose(-1, -2) / math.sqrt(head)).masked_fill(~torch.ones(tokens, tokens).tril().bool(), -1e9)
    (scores.softmax(-1) @ vs).pow(2).sum().backward()
    fresh = law(512).reshape(-1, n)
    cov, own = fresh.T @ fresh / len(fresh), x.reshape(-1, n).detach()
    kappa = lambda u, c: float(torch.trace(u @ c @ u.T) / torch.trace(c))  # noqa: E731
    us = [orthogonalise(m.grad, eps=0.0) for m in w]
    return ([kappa(u, cov) for u in us], kappa(us[1], own.T @ own / len(own)),
            float((w[1].grad @ v).norm() / w[1].grad.norm()))


def main():
    print("attention, per-token RMS spread 0 (sixth (11)) and 0.5 (refined): fresh kappa Q, K, V; own K; |G_K v|")
    for spread in (0.0, 0.5):
        for n in (64, 256, 1024):
            runs = [attention(n, seed, spread) for seed in (11, 23, 47)]
            fresh = np.mean([r[0] for r in runs], 0)
            print(f"  spread {spread} n {n:5d}: fresh {np.round(fresh, 4)}  own K {np.mean([r[1] for r in runs]):.4f}"
                  f"  |G_K v| {np.mean([r[2] for r in runs]):.2e}")
    print("  RoPE, spread 0, n 256:", np.round(attention(256, 11, 0.0, rope=True)[0], 4))
    v_phi = _gauss(lambda z: _silu(z) ** 2)
    print(f"SiLU v_phi {v_phi:.10f} (0.3557755198), 1/(4 v_phi) {1 / (4 * v_phi):.7f} (0.7026903), "
          f"a0 {_gauss(lambda z: z / (1 + math.exp(-z))):.10f} (0.2066209641)")
    print(f"ungated SiLU mean share {_gauss(_silu) ** 2 / v_phi:.6f} (0.119998), ReLU "
          f"{_gauss(lambda z: max(z, 0.0)) ** 2 / 0.5:.6f} (1/pi = {1 / math.pi:.6f})")
    for q, swiglu, ungated in ((0.1, 0.019200, 0.191997), (0.35, 0.135517, 0.387192), (0.75, 0.559234, 0.745646)):
        s = math.sqrt(1 - q * q)
        k = integrate.dblquad(lambda z2, z1: _silu(z1) * _silu(q * z1 + s * z2) * math.exp(-(z1 * z1 + z2 * z2) / 2)
                              / (2 * math.pi), -12, 12, -12, 12)[0]
        print(f"  q {q}: SwiGLU {q * k / v_phi:.6f} ({swiglu}), ungated {k / v_phi:.6f} ({ungated})")
    print(f"O mean share at q 0.1, S 16: {0.1 / (0.1 + 0.9 / 16):.4f} (0.64)")
    rng, worst = np.random.default_rng(2), math.inf
    for _ in range(2000):
        s_, m = int(rng.integers(2, 7)), rng.uniform(0.1, 2)
        logits = np.where(np.tril(np.ones((s_, s_))) > 0, rng.uniform(-m, m, (s_, s_)), -np.inf)
        a = np.exp(logits - logits.max(1, keepdims=True))
        a /= a.sum(1, keepdims=True)
        bound = (math.exp(-2 * m) / s_) ** s_ / s_ ** ((s_ - 1) / 2)
        worst = min(worst, np.linalg.svd(a, compute_uv=False).min() / bound)
    print(f"causal sigma_min / bound (12): min {worst:.3f} (>= 1)")
    for depth in (2, 8, 256):
        b = [np.array([-1 / math.sqrt(depth), (-1) ** l]) for l in range(depth)]
        total = sum(b)
        print(f"  (22) L {depth}: C_L {total @ total / sum(x @ x for x in b):.6f} (L/(L+1) = {depth / (depth + 1):.6f})")
    mu, f1 = 0.95, newton_schulz_polynomial(1.0)
    w, m_ema = np.zeros(2), np.zeros(2)
    for step in (1, 2):
        jac = np.array([3 + 40 * w[0], 1.0])
        grad = (3 * w[0] + 20 * w[0] ** 2 + w[1] + 1) * jac
        m_ema = mu * m_ema + (1 - mu) * grad
        y = (1 - mu) * grad + mu * m_ema
        update = -0.1 * np.sign(y)                    # per-weight scalar Muon at lr 0.1 / f(1): f(1) sign(y)
        print(f"  Nesterov step {step}: Y {np.round(y, 6)}, transported {np.round(jac * update, 6)}")
        w = w + update
    print(f"f(1) {f1:.16f}")


if __name__ == "__main__":
    main()
