"""Lemma D4 check (Price form of the delta mixer's kernel derivative): for a reduced head (c channels, one row of T
positions, rows q~, k~, v~ (c each), b~, a~ i.i.d. N(0, C), taps N(0, 1/4) fixed), omega_uv = o^_u . o^_v / c,

    d/ds E_{C + s delta} omega  =  E_C [ (1/2) sum_rows sum_{a != b} delta_ab d^2 omega / dx_{r,a} dx_{r,b} ]

(delta symmetric, zero diagonal). Left side: central difference with common random numbers; right side: the Price
integrand as sum_k lambda_k sum_r (u_k . d_r)^2 omega over the eigenpairs of delta
(forward-over-forward jvp, exact). Same forward as mixer.py (GDN), in torch."""
import torch
from torch.func import jvp, vmap

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
c, T, TAPS = 4, 5, 4
R = 3 * c + 2


def head(X, taps, eps):
    """X (R, T) Gaussian rows, taps (3, c, TAPS) -> omega (T, T)."""
    def conv(x, w):
        return sum(torch.nn.functional.pad(x[:, :T - j], (j, 0)) * w[:, j:j + 1] for j in range(TAPS))
    q, k, v = (torch.nn.functional.silu(conv(X[i * c:(i + 1) * c], taps[i])) for i in range(3))
    q, k = q / q.norm(dim=0), k / k.norm(dim=0)
    beta = torch.sigmoid(X[3 * c])
    alpha = torch.exp(-5 * torch.sigmoid(X[3 * c + 1] - 4))
    S = torch.zeros(c, c)
    outs = []
    for t in range(T):
        S = alpha[t] * S
        S = S + beta[t] * torch.outer(k[:, t], v[:, t] - k[:, t] @ S)
        outs.append(q[:, t] @ S)
    o = torch.stack(outs, 1)                                    # (c, T)
    oh = o / torch.sqrt((o * o).mean(0) + eps)
    return oh.T @ oh / c


def run(eps, n_fd, n_pr, batch, seed):
    g = torch.Generator().manual_seed(seed)
    idx = torch.arange(T)
    C = 0.5 ** (idx[:, None] - idx[None, :]).abs().double()
    delta = torch.randn(T, T, generator=g)
    delta = 0.3 * torch.sign(delta + delta.T)
    delta.fill_diagonal_(0)
    lam, U = torch.linalg.eigh(delta)
    dirs = torch.zeros(R * T, R, T)                              # direction e_r (x) u_k, weight lam_k
    for r in range(R):
        dirs[r * T:(r + 1) * T, r, :] = U.T
    weights = lam.repeat(R)
    h = 1e-3
    L0, Lp, Lm = (torch.linalg.cholesky(C + s * delta) for s in (0.0, h, -h))
    fwd = vmap(head, in_dims=(0, 0, None))

    def second(X, taps, d):
        f = lambda Y: head(Y, taps, eps)
        return jvp(lambda Y: jvp(f, (Y,), (d,))[1], (X,), (d,))[1]

    lap = vmap(lambda X, taps: torch.einsum("k,kij->ij", weights, vmap(second, in_dims=(None, None, 0))(X, taps, dirs)))
    fd, pr = [], []
    for _ in range(n_fd // batch):
        G = torch.randn(batch, R, T, generator=g)
        taps = torch.randn(batch, 3, c, TAPS, generator=g) / 2
        fd.append((fwd(G @ Lp.T, taps, eps) - fwd(G @ Lm.T, taps, eps)) / (2 * h))
    for _ in range(n_pr // batch):
        G = torch.randn(batch, R, T, generator=g)
        taps = torch.randn(batch, 3, c, TAPS, generator=g) / 2
        pr.append(0.5 * lap(G @ L0.T, taps))
    fd, pr = torch.cat(fd), torch.cat(pr)
    m1, m2 = fd.mean(0), pr.mean(0)
    se = torch.sqrt(fd.var(0) / len(fd) + pr.var(0) / len(pr))
    keep = torch.triu(torch.ones(T, T, dtype=torch.bool)) & (se > 0)
    z = ((m1 - m2) / se)[keep]
    print(f"eps={eps:g} n_fd={len(fd)} n_price={len(pr)}: entries {z.numel()} (u<=v, nonconstant), "
          f"max |z| = {z.abs().max():.2f}, rms z = {z.pow(2).mean().sqrt():.2f}")
    for u, v in ((1, 0), (2, 1), (3, 1), (4, 2), (4, 4)):
        print(f"  ({u},{v}) finite diff {m1[u, v]:+.5f}  Price {m2[u, v]:+.5f}  se {se[u, v]:.5f}"
              f"   sd of Price integrand {pr[:, u, v].std():.3f}  sd of fd {fd[:, u, v].std():.3f}")


if __name__ == "__main__":
    run(1e-2, 300000, 50000, 500, 0)
    run(1e-6, 300000, 50000, 500, 1)
