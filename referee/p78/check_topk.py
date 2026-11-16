"""Eq. (20)-(21): E[r_e | e in top-k, x] = sigma_r m_{N,k} x/|x|, by quadrature vs Monte Carlo."""
import numpy as np
from scipy import integrate, stats
from scipy.special import comb


def m_nk(N, k):
    h = lambda z: sum(comb(N - 1, j) * stats.norm.sf(z) ** j * stats.norm.cdf(z) ** (N - 1 - j) for j in range(k))
    return N / k * integrate.quad(lambda z: z * stats.norm.pdf(z) * h(z), -12, 12)[0]


rng = np.random.default_rng(0)
D = 6
for N, k in ((4, 2), (8, 2), (16, 8)):
    x = rng.standard_normal(D)
    r = rng.standard_normal((200000, N, D)) * 0.7
    sel = np.argsort(-(r @ x), axis=1)[:, :k]
    mean = np.take_along_axis(r, sel[..., None], 1).reshape(-1, D).mean(0)
    print(N, k, "quad", 0.7 * m_nk(N, k), "mc along x", mean @ x / np.linalg.norm(x),
          "off-axis", np.linalg.norm(mean - (mean @ x) * x / (x @ x)))
