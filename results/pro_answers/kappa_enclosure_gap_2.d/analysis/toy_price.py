"""Toy check of Price's formula to second order across the singular set (analysis.md, Lemma P, Cor. P2).

Two roles (q, k), two positions, D-dim channel vectors; each channel's 2-vector over positions is N(0, C_s),
C_s = [[1, c0 + s d], [c0 + s d, 1]]. F(X; M) = A M A^T with A_u. = softmax_a(beta <q_u/|q_u|, R_a k_a/|k_a|>):
bounded, a function of the unit vectors only, singular where some vector vanishes (codimension D).
Phi(s) = E F(X_s; C_s). Checks Phi'(s) = E[L F(.; C_s) + F(.; Delta)] and Phi''(s) = E[L^2 F(.; C_s) + 2 L F(.; Delta)]
(autodiff at C_s, independent samples) against central differences of Phi with common random numbers (CRN).
L = d * sum_roles <grad_{x_0}, grad_{x_1}> is evaluated by an unbiased Rademacher trace estimator (nested jvp);
the estimator is first checked against the exact Hessian contraction at fixed points.
"""
import math
import torch
from torch.func import hessian, jvp, vmap

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
D, BETA = 6, 2.0
R1 = torch.linalg.qr(torch.randn(D, D))[0]
ROT = torch.stack([torch.eye(D), R1])


def attn(x):  # x: (2 roles, 2 positions, D)
    u = x / torch.sqrt((x * x).sum(dim=-1, keepdim=True))
    keys = torch.einsum('aij,aj->ai', ROT, u[1])
    w = torch.exp(BETA * u[0] @ keys.T)  # scores bounded by BETA: no overflow
    return w / w.sum(dim=-1, keepdim=True)


def F(x, m):
    a = attn(x)
    return a @ m @ a.T


def mixed(fun, z):
    """x -> v^T Hess(fun) w with v = z on position 0, w = z on position 1 (z: (2 roles, D)); E_z = sum_r tr H_{r0,r1}."""
    zero = torch.zeros_like(z)
    v, w = torch.stack([z, zero], dim=1), torch.stack([zero, z], dim=1)
    return lambda x: jvp(lambda y: jvp(fun, (y,), (w,))[1], (x,), (v,))[1]


def L_exact(fun, d):
    def lf(x):
        h = hessian(fun)(x)
        return d * sum(torch.einsum('...cc->...', h[..., r, 0, :, r, 1, :]) for r in range(2))
    return lf


def mat(c):
    return torch.tensor([[1.0, c], [c, 1.0]])


def sample(g, c):  # g: (N, 2 roles, D, 2 positions) standard normal; returns X (N, 2 roles, 2 positions, D)
    return torch.einsum('pq,nrdq->nrpd', torch.linalg.cholesky(mat(c)), g)


def estimators(cs, d):
    mc, mdel = mat(cs), torch.tensor([[0.0, d], [d, 0.0]])
    fc, fd = (lambda y: F(y, mc)), (lambda y: F(y, mdel))

    def j(x, z1, z2):
        return d * mixed(fc, z1)(x) + fd(x)

    def h(x, z1, z2):  # independent z1, z2: unbiased for L^2 F(C_s) + 2 L F(Delta)
        return torch.stack([d * d * mixed(mixed(fc, z2), z1)(x), 2 * d * mixed(fd, z1)(x)])
    return j, h


def check_trace_estimator(n=20, k=4000):
    """Max relative error of the averaged Rademacher estimator against the exact Hessian contraction."""
    worst = 0.0
    for _ in range(n):
        x = torch.randn(2, 2, D)
        exact = L_exact(lambda y: F(y, mat(0.4)), 1.0)(x)
        z = torch.randint(0, 2, (k, 2, D)).double() * 2 - 1
        est = vmap(lambda zz: mixed(lambda y: F(y, mat(0.4)), zz)(x))(z)
        err = (est.mean(0) - exact).abs().max() / (est.std(0).max() / math.sqrt(k))
        worst = max(worst, err.item())
    return worst


def run(c0, d, s, n_fd, n_ad, delta=0.02, chunk=20000):
    cs = c0 + s * d
    d1s, d2s = [], []
    for i in range(0, n_fd, chunk):
        g = torch.randn(min(chunk, n_fd - i), 2, D, 2)
        phi = [vmap(lambda y: F(y, mat(cs + t * d)))(sample(g, cs + t * d)) for t in (-delta, 0.0, delta)]
        d1s.append((phi[2] - phi[0]) / (2 * delta))
        d2s.append((phi[2] - 2 * phi[1] + phi[0]) / delta ** 2)
    j_fun, h_fun = estimators(cs, d)
    js, hs = [], []
    for i in range(0, n_ad, chunk):
        m = min(chunk, n_ad - i)
        x = sample(torch.randn(m, 2, D, 2), cs)
        z1 = torch.randint(0, 2, (m, 2, D)).double() * 2 - 1
        z2 = torch.randint(0, 2, (m, 2, D)).double() * 2 - 1
        js.append(vmap(j_fun)(x, z1, z2))
        hs.append(vmap(h_fun)(x, z1, z2))
    h2 = torch.cat(hs)
    out = []
    cases = (("Phi'", torch.cat(d1s), torch.cat(js)), ("Phi''", torch.cat(d2s), h2.sum(1)),
             ("Phi'' without 2LF(Delta)", torch.cat(d2s), h2[:, 0]))
    for name, a, b in cases:
        for (u, v) in ((0, 0), (0, 1), (1, 1)):
            ma, sa = a[:, u, v].mean(), a[:, u, v].std() / math.sqrt(a.shape[0])
            mb, sb = b[:, u, v].mean(), b[:, u, v].std() / math.sqrt(b.shape[0])
            z = (ma - mb) / math.sqrt(sa ** 2 + sb ** 2)
            out.append(f'  {name:6s}({u},{v}): CRN-FD {ma:+.6f} +- {sa:.6f}   Price {mb:+.6f} +- {sb:.6f}   z = {z:+.2f}')
    return out


if __name__ == '__main__':
    print(f'D = {D}, beta = {BETA}; FD step 0.02 (bias O(step^2)); z = difference / combined standard error')
    print(f'trace estimator vs exact Hessian contraction, 20 points x 4000 draws: max |z| = {check_trace_estimator():.2f}')
    for c0, d, s in ((0.3, 0.4, 0.5), (0.6, 0.35, 1.0), (-0.5, 0.3, 0.5), (0.8, 0.15, 1.0)):
        print(f'c0 = {c0}, Delta_01 = {d}, s = {s} (C_s,01 = {c0 + s * d:.3f})')
        print('\n'.join(run(c0, d, s, n_fd=1000000, n_ad=1000000)))
