"""Price on Z has a singular term (literal.md, Lemma S and Proposition P).

Z^tau: every |x| in Z replaced by sqrt(x^2 + tau^2).  L_Delta f = (1/2) sum_roles sum_{a != b} Delta_ab <grad_a, grad_b> f
is computed exactly by double backward (one pass per position and channel).  At tau = 0 autograd differentiates |x| to
sign(x) and sign to 0, i.e. it returns the regular (a.e.) part only.
Reported, for one sign corner Delta = rho * S and e = rho on all off-diagonal entries:
  total   = E <grad Z, (1/2) Delta C^-1 X>   (Stein form: the true d/ds E_{C_s} Z at s = 0)
  fd      = (E_{C+h Delta} Z - E_{C-h Delta} Z) / 2h   by common random numbers (independent check of total)
  per tau: E L_Delta Z^tau (must tend to total as tau -> 0; at tau = 0 it is the regular part, total - it = singular term),
           sqrt(E (L_Delta Z^tau)^2), max over samples of |L_Delta Z^tau| (all / rho^2), and E (Z^tau - Z) / rho;
           then the box functional Z2^tau = sup_{|Delta| <= e} |L_Delta Z^tau| and the smoothing gap, both / rho^2
           (Proposition P(ii'): E_{C_s} Z <= E Z + E gap + E Z2^tau + theta L2(Z2^tau)).
usage: singular.py      (log singular.log)
       singular.py B    (log singular_B.log)"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zlit  # noqa: E402
from validate import corr  # noqa: E402

torch.set_num_threads(1)
DT = torch.float64


def hessian_trace(q, k, C, e, u, v, r, tau):
    """(Z^tau (n,), M (n,T,T)) with M_ab = sum_roles sum_channels d^2 Z^tau / dx_{a,d} dx_{b,d}."""
    q = q.clone().requires_grad_(True)
    k = k.clone().requires_grad_(True)
    z = zlit.Z_entry(q, k, C, e, u, v, r, tau=tau)
    gq, gk = torch.autograd.grad(z.sum(), (q, k), create_graph=True)
    n, H, T, D = q.shape
    M = torch.zeros(n, T, T, dtype=DT)
    for a in range(T):
        for d in range(D):
            hk, = torch.autograd.grad(gk[:, a, d].sum(), k, retain_graph=True)
            M[:, a] += hk[:, :, d]
            for h in range(H):
                hq, = torch.autograd.grad(gq[:, h, a, d].sum(), q, retain_graph=True)
                M[:, a] += hq[:, h, :, d]
    return z.detach(), M


def price(q, k, C, e, u, v, r, Delta, tau):
    """(Z^tau, L_Delta Z^tau, Z2^tau = sup over the box of |L_Delta Z^tau|) per sample."""
    z, M = hessian_trace(q, k, C, e, u, v, r, tau)
    off = 1 - torch.eye(M.shape[-1], dtype=DT)
    return z, 0.5 * (M * Delta * off).sum((-1, -2)), 0.5 * (M.abs() * e).sum((-1, -2))


def mean_se(x, groups=10):
    m = x.reshape(groups, -1).mean(1)
    return m.mean().item(), m.std().item() / math.sqrt(groups)


def main(n, entries=((1, 1), (1, 3)), taus=(0.0, 0.1, 0.03, 0.01, 0.003), paired=False):
    r, D, H = 2, 16, 1
    T = 2 * r
    g = torch.Generator().manual_seed(4)
    C = corr(T, g, floor=0.3)
    off = 1 - torch.eye(T, dtype=DT)
    rho = 0.02
    e = rho * off
    S = torch.triu(torch.randn(T, T, generator=g, dtype=DT).sign(), 1)
    S = S + S.T
    Delta = rho * S
    L = torch.linalg.cholesky(C)
    V = 0.5 * Delta @ torch.linalg.inv(C)
    lam = torch.linalg.eigvalsh(C)[0].item()
    print(f"rows of {r}, D = {D}, heads = {H}; lambda_min = {lam:.4f}; rho = {rho}; sign corner S =\n{S}")
    batch = 2000
    for (u, v) in entries:
        gen = torch.Generator().manual_seed(9)
        stein, fd, lz, gap, inG = [], [], {t: [] for t in taus}, {t: [] for t in taus}, []
        xis = {t: [] for t in taus}
        z2 = {t: [] for t in taus}
        hstep = 0.25
        Lp, Lm = torch.linalg.cholesky(C + hstep * Delta), torch.linalg.cholesky(C - hstep * Delta)
        for _ in range(n // batch):
            xi = zlit.noise(batch, H, D, T, gen)
            q, k = zlit.apply(L, xi)
            z, gq, gk = zlit.grads(q, k, C, e, u, v, r)
            stein.append((gk * torch.einsum("ab,nbd->nad", V, k)).sum((-1, -2))
                         + (gq * torch.einsum("ab,nhbd->nhad", V, q)).sum((-1, -2, -3)))
            fd.append((zlit.Z_entry(*zlit.apply(Lp, xi), C, e, u, v, r)
                       - zlit.Z_entry(*zlit.apply(Lm, xi), C, e, u, v, r)) / (2 * hstep))
            inG.append((q.pow(2).sum(-1).flatten(1).min(1).values >= D / 4) & (k.pow(2).sum(-1).min(1).values >= D / 4))
            for t in taus:
                zt, lt, z2t = price(q, k, C, e, u, v, r, Delta, t)
                lz[t].append(lt)
                z2[t].append(z2t)
                gap[t].append(zt - z)
                kap = math.sqrt(D)
                rs2 = (kap / k.norm(dim=-1)).max(-1).values ** 2
                p = kap / q.norm(dim=-1)
                xis[t].append((2 * (3 + 1.5 * (rs2[:, None] + t) + 6 * rho + rho * r * (p[:, :, u] + p[:, :, v] + r * t))).mean(1))
        G = torch.cat(inG)
        alpha = e.norm().item() / lam
        z2T = zlit.z2t(*zlit.apply(L, zlit.noise(20000, H, D, T, torch.Generator().manual_seed(10))), C, e, u, v, r, alpha=alpha)[1] / rho ** 2
        print(f"entry ({u},{v}), n = {n}, P(G) = {G.double().mean().item():.3f}; alpha = {alpha:.3f}; for comparison the transport "
              f"functional: E Z2T/rho^2 = {z2T.mean().item():.2f}, L2 = {z2T.pow(2).mean().sqrt().item():.2f}")
        print("   total (Stein) / rho^2 = %+.4f+-%.4f     fd (h = %.2f) / rho^2 = %+.4f+-%.4f" % (
            *mean_se(torch.cat(stein) / rho ** 2), hstep, *mean_se(torch.cat(fd) / rho ** 2)))
        for t in taus:
            x = torch.cat(lz[t]) / rho ** 2
            m, se = mean_se(x)
            print(f"   tau = {t:<6g} E L Z^tau = {m:+.4f}+-{se:.4f}   L2 = {x.pow(2).mean().sqrt().item():8.3f}   "
                  f"max|.| = {x.abs().max().item():9.2f}   max on G = {x[G].abs().max().item():9.2f}   "
                  f"tau * max on G = {t * x[G].abs().max().item():7.3f}   E(Z^tau - Z)/rho = {torch.cat(gap[t]).mean().item() / rho:.4f}"
                  + (f"   min, max (Z^tau - Z)/(rho tau xi_tau) = {(torch.cat(gap[t]) / (rho * t * torch.cat(xis[t]))).min().item():.3f}, "
                     f"{(torch.cat(gap[t]) / (rho * t * torch.cat(xis[t]))).max().item():.3f}" if t else ""),
                  flush=True)
            y = torch.cat(z2[t]) / rho ** 2
            gp = torch.cat(gap[t]) / rho ** 2
            print(f"        Z2^tau = sup_box |L Z^tau|: E = {y.mean().item():.3f}, L2 = {y.pow(2).mean().sqrt().item():.3f}, "
                  f"max on G = {y[G].max().item():.2f};  gap (Z^tau - Z)/rho^2: E = {gp.mean().item():.3f}, "
                  f"L2 = {gp.pow(2).mean().sqrt().item():.3f}, max on G = {gp[G].max().item():.2f};  "
                  f"E gap + E Z2^tau = {(gp + y).mean().item():.3f}")
            if paired and t:
                print("        singular part on the same samples: E (L Z^tau - L Z^0) / rho^2 = %+.5f+-%.5f" % mean_se(x - torch.cat(lz[0.0]) / rho ** 2))


def regular_zero():
    """A point of G where the single bracket gamma = <g_10, g_11> of Z_11 (rows of 2, one head) vanishes with
    Q_Delta(grad gamma) = 2 Delta_01 <grad_{k_0} gamma, grad_{k_1} gamma> != 0; tau * L_Delta Z^tau there -> psi Q / 2."""
    r, D, H = 2, 16, 1
    g = torch.Generator().manual_seed(4)
    C = corr(2 * r, g, floor=0.3)
    rho = 0.02
    e = rho * (1 - torch.eye(4, dtype=DT))
    Delta = e.clone()
    q, k = zlit.sample(C, 4000, H, D, g)

    def gamma(kk, qq):
        A, gv, _, _ = zlit.row(qq, kk, 1, r)
        return (gv[:, 0, 0] * gv[:, 0, 1]).sum(-1), A[:, 0, 1]

    i = gamma(k, q)[0].abs().argmin()
    q0, k0 = q[i:i + 1], k[i:i + 1].clone()
    for _ in range(30):                                   # Newton on k_1 along grad_{k_1} gamma
        kk = k0.clone().requires_grad_(True)
        val = gamma(kk, q0)[0]
        gr, = torch.autograd.grad(val.sum(), kk)
        k0[:, 1] -= val.detach()[:, None] * gr[:, 1] / gr[:, 1].pow(2).sum(-1, keepdim=True)
    kk = k0.clone().requires_grad_(True)
    val, s = gamma(kk, q0)
    gr, = torch.autograd.grad(val.sum(), kk)
    cross = (gr[0, 0] * gr[0, 1]).sum().item()
    psi = (2 * rho * s * (1 - s) * (1 - C[0, 1] + 12 * rho)).item()
    norms = torch.cat([k0.pow(2).sum(-1).flatten(), q0.pow(2).sum(-1).flatten()])
    print(f"regular zero of gamma: gamma = {val.item():.2e}; min |x|^2 = {norms.min().item():.2f} (G needs >= {D / 4}); "
          f"<grad_k0 gamma, grad_k1 gamma> = {cross:+.5f}; psi = {psi:.6f}; psi * Delta_01 * cross = {psi * rho * cross:+.4e}")
    for t in (1e-2, 1e-3, 1e-4, 1e-5):
        lt = price(q0, k0, C, e, 1, 1, r, Delta, t)[1].item()
        print(f"   tau = {t:g}: L_Delta Z^tau = {lt:+.4e}, tau * L_Delta Z^tau = {t * lt:+.4e}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "B":      # smaller tau, entry (1,3) only, paired differences
        main(12000, entries=((1, 3),), taus=(0.0, 0.003, 0.001, 0.0003, 0.0001), paired=True)
    else:
        regular_zero()
        main(20000)
