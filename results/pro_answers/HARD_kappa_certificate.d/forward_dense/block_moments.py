"""Conditional centred moments m_j = E ||xi||_F^j (j = 2..6) of the chain's two empirical-moment particles at the
limit point of each layer (forward_dense.md §6): the attention KV group's T x T matrix (1/256) sum_{h in g} Y_h^T Y_h
and the SwiGLU particle's h h^T, by Monte Carlo over the declared law (numerical: orders of magnitude for the block
table, not constants of a certificate). Also sol's bracket per block, per unit L_j, divided by multiplicity^3."""
import torch
import torch.nn.functional as F

import chain as C
import limit as L

torch.set_num_threads(1)
gen = torch.Generator().manual_seed(5)
k = torch.eye(C.T, dtype=torch.float64)


def moments(xi):
    norm = xi.flatten(1).norm(dim=1)
    return [norm.pow(j).mean().item() for j in range(2, 7)]


def bracket(m, mult):
    m2, m3, m4, m5, m6 = m
    return [(m4 + 3 * m2 ** 2) / 24 / mult ** 3, (m5 + 10 * m3 * m2) / 120 / mult ** 3,
            (m6 + 15 * m4 * m2 + 10 * m3 ** 2 + 15 * m2 ** 3) / 720 / mult ** 3]


for layer in range(C.DEPTH):
    kh = L.normalised(k)
    groups = 3000
    y = C.attention(C.root(kh).T * C.T ** 0.5, groups, gen)             # (groups * 256, T)
    per = torch.einsum("gca,gcb->gab", *(2 * [y.reshape(groups, 4 * C.HEAD, C.T)])) / (4 * C.HEAD)
    g_y = per.mean(0)
    m = moments(per - g_y)
    cross = moments((per - g_y)[:, C.P:, :C.P])
    print(f"layer {layer} attention group (m = 1): tr G_Y / T = {g_y.diagonal().mean():.4f}  m_2..m_6 = "
          + " ".join(f"{v:.3e}" for v in m) + "  cross block: " + " ".join(f"{v:.3e}" for v in cross))
    print("    sol's brackets / 1^3 (L4, L5, L6 terms):", " ".join(f"{v:.3e}" for v in bracket(m, 1)))
    k = k + L.attention_kernel(kh, 400, gen)
    kh = L.normalised(k)
    r = C.root(kh)
    count = 40000
    u1, u3 = (torch.randn(count, C.T, generator=gen, dtype=torch.float64) @ r.T for _ in range(2))
    h = F.silu(u1) * u3
    g_h = kh * L.silu_kernel(kh)
    norm2 = (h.pow(2).sum(1).pow(2) - 2 * ((h @ g_h) * h).sum(1) + g_h.pow(2).sum()).clamp_min(0)   # ||h h^T - G||_F^2
    m = [norm2.pow(j / 2).mean().item() for j in range(2, 7)]
    print(f"layer {layer} SwiGLU particle (m = 704): tr G_H / T = {g_h.diagonal().mean():.4f}  m_2..m_6 = "
          + " ".join(f"{v:.3e}" for v in m))
    print("    sol's brackets / 704^3:", " ".join(f"{v:.3e}" for v in bracket(m, 704)))
    k = k + g_h
    print(f"    stream Gram after layer {layer}: mean diag {k.diagonal().mean():.4f}, min diag {k.diagonal().min():.4f}, "
          f"lambda_min(K~) {torch.linalg.eigvalsh(L.normalised(k))[0]:.4f}")
