"""The routed product's correlation rho (P78): `route.ALIGNED_ROUTED_PRODUCT` states it derived, between 0 and the
aligned gain k. Verified on the shipped `torch_ops.route`: rho_0 = E sum_{e != f} <X_e, X_f> / ((k - 1) E sum_e |X_e|^2)
for X_e = ds_e dv_e, the first-order change of one sign step (a jvp, eta -> 0) of a block with scores sqrt(softplus(R x)),
values B (silu(G x) U x), selection held, loss = cross-entropy of the stream plus the routed sum through W."""
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.special import expit
from torch.func import jvp

from tensor_engine import torch_ops

DTYPE = torch.float64
HALF_NORMAL = math.sqrt(2 / math.pi)         # E|u| for u ~ N(0, 1)


def _phi(z):
    return F.softplus(z).sqrt()


def _members(theta, toks, cfg):
    """Scores (P, N) and values (P, N, D) of every member."""
    x = theta["E"][:, toks].T
    hidden = F.silu(torch.einsum("nfd,pd->pnf", theta["G"], x)) * torch.einsum("nfd,pd->pnf", theta["U"], x)
    return _phi(x @ theta["R"].T), torch.einsum("ndf,pnf->pnd", theta["B"], hidden)


def _one_seed(cfg, seed):
    """(sum over positions of |sum_e X_e|^2 - sum_e |X_e|^2, sum_e |X_e|^2) for one draw."""
    D, V, P, k, N, F_ = (cfg[key] for key in ("D", "V", "P", "k", "N", "F"))
    gen = torch.Generator().manual_seed(seed)
    sd = cfg["sig"]
    draw = lambda *shape, s: torch.randn(*shape, generator=gen, dtype=DTYPE) * s
    theta = dict(E=draw(D, V, s=sd["E"]), R=draw(N, D, s=sd["r"]), G=draw(N, F_, D, s=sd["in"]),
                 U=draw(N, F_, D, s=sd["in"]), B=draw(N, D, F_, s=sd["out"]), W=draw(V, D, s=sd["W"]))
    toks = torch.randint(V, (P,), generator=gen)
    labels = torch.randint(V, (P,), generator=gen)
    index = _members(theta, toks, cfg)[0].topk(k, dim=-1).indices

    def loss(t):
        scores, values = _members(t, toks, cfg)
        out = t["E"][:, toks].T + torch_ops.route(scores, values, k, normalize=False, index=index)
        return F.cross_entropy(out @ t["W"].T, labels)

    leaves = {name: value.clone().requires_grad_() for name, value in theta.items()}
    grads = torch.autograd.grad(loss(leaves), list(leaves.values()))
    step = {name: -torch.sign(grad) for name, grad in zip(leaves, grads)}
    if cfg["frozen_E"]:
        step["E"] = torch.zeros_like(step["E"])
    _, (ds, dv) = jvp(lambda t: _members(t, toks, cfg), (theta,), (step,))
    total = torch_ops.route(ds, dv, k, normalize=False, index=index)             # sum_e ds_e dv_e
    diagonal = torch_ops.route(ds * ds, (dv * dv).sum(-1), k, normalize=False, index=index)
    return ((total * total).sum() - diagonal.sum()).item(), diagonal.sum().item()


def _rho(cfg, seeds, start=0):
    """rho_0 as a ratio of expectations (not a mean of per-seed ratios) and its delta-method standard error."""
    draws = torch.tensor([_one_seed(cfg, seed) for seed in range(start, start + seeds)], dtype=DTYPE)
    cross, diagonal = draws[:, 0], draws[:, 1]
    ratio = cross.sum() / diagonal.sum()
    error = (cross - ratio * diagonal).std() * math.sqrt(seeds) / diagonal.sum()
    return (ratio / (cfg["k"] - 1)).item(), (error / (cfg["k"] - 1)).item()


def _wide_cfg(D, V, P, k, kappa, F_, frozen_E=False):
    """Unit-scale variances of the fixed-width regime: input weights D^-1/2, outputs F^-1/2, `k / kappa` members."""
    return dict(D=D, V=V, P=P, k=k, N=round(k / kappa), F=F_, frozen_E=frozen_E,
                sig=dict(E=1.0, r=D ** -0.5, **{"in": D ** -0.5}, W=D ** -0.5, out=F_ ** -0.5))


def _s7_cfg(k):
    """D = P = F = 1, V = 2, kappa = 1, every variance 1."""
    return dict(D=1, V=2, P=1, k=k, N=k, F=1, frozen_E=False, sig=dict(E=1.0, r=1.0, W=1.0, out=1.0, **{"in": 1.0}))


def _r_star(step=1e-3, radius=9.0):
    """r* = A / B of P78 (56): A = E_x (E[C | x])^2, B = E (O^2 + C^2), by a trapezoid rule on the Gaussian density (nodes
    on the kinks at 0). The (u, b) expectations are exact (O and C are polynomials in |u|, |b|, half-normal moments)
    and r, g enter separately, so per x there are two 1-D integrals, over r and over g."""
    h = HALF_NORMAL
    grid = np.arange(-radius, radius + step / 2, step)
    density = np.exp(-grid ** 2 / 2) / math.sqrt(2 * math.pi) * step
    r = grid[:, None]
    g = grid[None, :]
    numerator = total_both = 0.0
    for x, wx in zip(grid, density):
        gate = expit(g * x)
        psi, dpsi = g * x * gate, gate * (1 + g * x * (1 - gate))
        s = psi + g * x * dpsi                                               # q = b u s
        sgn = np.sign(x * psi)
        alpha, beta = np.abs(x * psi), x * x * np.abs(dpsi)                  # A = alpha (|u| + |b|) + beta |b u|
        sq_A = alpha ** 2 * (2 + 2 * h ** 2) + 4 * alpha * beta * h + beta ** 2
        gw = density[None, :]
        e_A = (gw * (2 * alpha * h + beta * h ** 2)).sum()
        e_sgn_s = (gw * sgn * s).sum() * h ** 2
        e_sq = (gw * (sq_A + s ** 2)).sum()
        e_cross = (gw * sgn * s * (2 * alpha * h + beta)).sum()
        dphi = expit(r * x) / (2 * np.sqrt(np.logaddexp(0, r * x)))
        rw = density[:, None]
        e_C = (rw * dphi * (r * e_A + abs(x) * e_sgn_s)).sum()
        both = (rw * dphi ** 2 * ((x ** 2 + r ** 2) * e_sq + 4 * r * abs(x) * e_cross)).sum()
        numerator += wx * e_C ** 2
        total_both += wx * both
    return float(numerator / total_both)


@pytest.mark.slow
def test_rho_tends_to_r_star_and_the_count_grows_with_k():
    """P78 section 7 (D = P = F = 1, V = 2, kappa = 1, a trained stream): rho_0(k) falls to r* > 0, the quadrature of (56),
    so the count 1 + rho_0 (k - 1) grows without bound: the aligned gain k is attained in exponent. The k^-1/2 gap to r*
    (0.0027 at k = 2048 in the report's 4000-seed run) is at most 0.004, beyond 3 standard errors."""
    r_star = _r_star()
    assert 0.02 < r_star < 0.023, r_star                  # pins the quadrature to the report's Monte Carlo 0.0221 +- 0.0002
    ks = (8, 32, 128, 512, 2048)
    rho = {k: _rho(_s7_cfg(k), 3000) for k in ks}
    mean, error = rho[ks[-1]]
    assert 0 < mean - r_star <= 0.004 + 3 * error, (mean, error, r_star)
    counts = [1 + rho[k][0] * (k - 1) for k in ks]
    assert all(a < b for a, b in zip(counts, counts[1:])), counts
    assert counts[-1] > 0.5 * r_star * (ks[-1] - 1), counts


@pytest.mark.slow
def test_rho_is_positive_with_a_trained_stream_and_zero_with_it_frozen():
    """P78 section 6 / 8 (D = 2, P = V = 4, F = 2, kappa = 1/2, k = 64): rho_0 > 0 when the stream is trained (it feeds
    scores and values), ~ 0 when it is frozen. The standard error is calibrated on the exact null of P78 (19) (P = 1,
    V = 2, a frozen stream: rho_0 = 0 at every size): its replicates' z-scores stay within 3.5, so the frozen
    reading is judged on the same scale."""
    k = 64
    null = [_rho(_wide_cfg(2, 2, 1, 8, 0.5, 2, frozen_E=True), 300, start=300 * i) for i in range(10)]
    z = [mean / error for mean, error in null]
    assert max(abs(v) for v in z) < 3.5 and abs(np.mean(z)) < 1.5, z
    trained, trained_error = _rho(_wide_cfg(2, 4, 4, k, 0.5, 2), 1500, start=20000)
    frozen, frozen_error = _rho(_wide_cfg(2, 4, 4, k, 0.5, 2, frozen_E=True), 1500, start=20000)
    assert trained / trained_error > 5, (trained, trained_error)
    assert abs(frozen / frozen_error) < 3.5 and frozen < trained / 5, (frozen, frozen_error, trained)
