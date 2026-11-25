"""Blind checks of the 'literal G2' worker's statements (objects from literal/zlit.py; no proof was read).

L-g   sup of |d/dk (P_k y/|k|)[delta]| |k|^2 / (|y||delta|)  (claimed 2/sqrt 3, sharp)
L-U2  exact change of E rho|x_0 - x_1| against the claimed lower bound
L-T   (i)  pointwise |<grad Z, (1/2) Delta C_t^{-1} X>| <= Z2^T(e; X, C^) on the box, alpha < 1
      (ii) transport identity E_{C_1} Z - E_{C^} Z = int_0^1 E_{C_t} <grad Z, (1/2) Delta C_t^{-1} X> dt (Monte Carlo)
      (iii) Lemma-D pathwise bounds of zlit.lemma_d_bounds, per position / per head (worst weights), any X
      (iv) on G at D = 64, H = 4: Z2^T <= rho [(107 + 144 rho) max_a om^k_a + (13.3 + 17.8 rho) sum_h (om^q_u + om^q_v)]
"""
import importlib.util
import math
import pathlib
import sys
import time

import mpmath as mp
import torch

torch.set_num_threads(1)
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ref_common as rc  # noqa: E402

spec = importlib.util.spec_from_file_location("zlit", HERE.parent / "literal" / "zlit.py")
zlit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zlit)
DT = torch.float64
gen = torch.Generator().manual_seed(909)
t0 = time.time()

print("== L-g: differential of k -> P_k y / |k|")
for Dm in (2, 3, 8):
    par = torch.randn(4000, 3, Dm, generator=gen, dtype=DT).requires_grad_(True)
    opt = torch.optim.Adam([par], lr=0.03)
    best = 0.0
    for it in range(500):
        k, y, dl = par[:, 0], par[:, 1], par[:, 2]
        f = lambda kk: (y - kk * (kk * y).sum(-1, keepdim=True) / (kk * kk).sum(-1, keepdim=True)) / kk.norm(dim=-1, keepdim=True)
        dv = torch.func.jvp(f, (k,), (dl,))[1]
        ratio = dv.norm(dim=-1) * (k * k).sum(-1) / (y.norm(dim=-1) * dl.norm(dim=-1))
        best = max(best, ratio.max().item())
        opt.zero_grad()
        (-ratio.sum()).backward()
        opt.step()
    print(f"  dimension {Dm}: max ratio {best:.12f}   2/sqrt(3) = {2 / math.sqrt(3):.12f}")

print("== L-U2: W = rho |x_0 - x_1|, C^_01 = 1 - lambda, Delta_01 = -rho, alpha = sqrt(2) rho / lambda")
mp.mp.dps = 30
for dch in (1, 64):
    for lam, alpha in [(1e-1, 0.5), (1e-3, 0.5), (1e-5, 0.5), (1e-3, 0.9), (1e-3, 0.05)]:
        rho = mp.mpf(alpha) * lam / mp.sqrt(2)
        En = mp.sqrt(2) * mp.gamma(mp.mpf(dch + 1) / 2) / mp.gamma(mp.mpf(dch) / 2)       # E |xi_d|
        change = rho * En * (mp.sqrt(2 * (lam + rho)) - mp.sqrt(2 * mp.mpf(lam)))
        claim = rho**2 / mp.sqrt(mp.pi * (1 + mp.mpf(alpha) / mp.sqrt(2)) * lam)
        print(f"  channels {dch:2d} lambda {lam:.0e} alpha {alpha}: exact change {mp.nstr(change, 8)}  claimed lower bound {mp.nstr(claim, 8)}  "
              f"ratio {mp.nstr(change / claim, 8)}  change/rho^2 = {mp.nstr(change / rho**2, 6)}")

print("== L-T (i),(ii): r = 2, D = 10, H = 2")
r, D, H = 2, 10, 2
T = 2 * r
Ch = rc.rand_corr(T, gen, mix=0.6)
lam = torch.linalg.eigvalsh(Ch)[0].item()
worst = 0.0
for trial in range(12):
    e = torch.rand(T, T, generator=gen, dtype=DT) * (torch.rand(T, T, generator=gen) > 0.25)
    e = torch.maximum(e, e.T)
    e = e - torch.diag(e.diagonal())
    alpha = [0.1, 0.5, 0.9, 0.99][trial % 4]
    e = e * alpha * lam / e.norm()
    sg = torch.sign(torch.randn(T, T, generator=gen, dtype=DT))
    Dl = e * torch.triu(sg, 1)
    Dl = Dl + Dl.T
    for t in (0.0, 0.5, 1.0):
        Ct = Ch + t * Dl
        q, k = zlit.sample(Ct, 400, H, D, gen)
        for (u, v) in [(1, 1), (3, 1), (3, 2), (1, 0)]:
            z, z2, _, _ = zlit.z2t(q, k, Ch, e, u, v, r, alpha=alpha)
            _, gq, gk = zlit.grads(q, k, Ch, e, u, v, r)
            M = 0.5 * Dl @ torch.linalg.inv(Ct)
            lhs = (gk * torch.einsum('ab,nbd->nad', M, k)).sum((-1, -2)) + (gq * torch.einsum('ab,nhbd->nhad', M, q)).sum((-1, -2, -3))
            worst = max(worst, (lhs.abs() / z2).max().item())
print(f"  (i) max |<grad Z, (1/2) Delta C_t^-1 X>| / Z2^T over 12 boxes x 3 t x 4 entries x 400 samples: {worst:.6f}")
alpha = 0.6
e = torch.full((T, T), 1.0, dtype=DT) - torch.eye(T, dtype=DT)
e = e * alpha * lam / e.norm()
Dl = e * torch.triu(torch.sign(torch.randn(T, T, generator=gen, dtype=DT)), 1)
Dl = Dl + Dl.T
C1 = Ch + Dl
N = 400000
for (u, v) in [(1, 1), (3, 1), (3, 2)]:
    xi = zlit.noise(N, H, D, T, gen)
    z0 = zlit.Z_entry(*zlit.apply(torch.linalg.cholesky(Ch), xi), Ch, e, u, v, r)
    z1 = zlit.Z_entry(*zlit.apply(torch.linalg.cholesky(C1), xi), Ch, e, u, v, r)
    d = z1 - z0
    acc = []
    z2s = []
    for i in range(20):
        t = (i + 0.5) / 20
        Ct = Ch + t * Dl
        q, k = zlit.sample(Ct, 20000, H, D, gen)
        zz, gq, gk = zlit.grads(q, k, Ch, e, u, v, r)
        M = 0.5 * Dl @ torch.linalg.inv(Ct)
        acc.append((gk * torch.einsum('ab,nbd->nad', M, k)).sum((-1, -2)) + (gq * torch.einsum('ab,nhbd->nhad', M, q)).sum((-1, -2, -3)))
        z2s.append(zlit.z2t(q[:2000], k[:2000], Ch, e, u, v, r, alpha=alpha)[1].mean().item())
    acc = torch.stack(acc)
    rhs, rse = acc.mean().item(), (acc.var(1).sum() / 20000).sqrt().item() / 20
    print(f"  (ii) ({u},{v}): E_C1 Z - E_C^ Z = {d.mean().item():+.6f} +- {d.std().item() / N**0.5:.6f};  int E<grad Z, v> dt = {rhs:+.6f} +- {rse:.6f}"
          f"  [midpoint rule, 20 nodes];  E Z = {z0.mean().item():.5f};  sup_t E Z2^T ~ {max(z2s):.5f}")

print("== L-T (iii): Lemma-D bounds, worst weights (om_k[a] = 1/r_a one position at a time; om_q one (h, position) at a time)")
worst_k = worst_q = 0.0
for trial in range(60):
    r_, D_, H_ = [(2, 4, 2), (3, 6, 2), (3, 16, 1), (4, 8, 2)][trial % 4]
    T_ = 2 * r_
    n = 64
    Cc = rc.rand_corr(T_, gen) if trial % 3 else torch.ones(T_, T_, dtype=DT)
    q = torch.randn(n, H_, T_, D_, generator=gen, dtype=DT)
    k = torch.randn(n, T_, D_, generator=gen, dtype=DT)
    if trial % 2:
        k = k * torch.exp(1.5 * torch.randn(n, T_, 1, generator=gen, dtype=DT))
        q = q * torch.exp(1.5 * torch.randn(n, H_, T_, 1, generator=gen, dtype=DT))
    if trial % 5 == 0:                                          # peaked softmax: queries aligned with a key
        ang = zlit.angles(r_, D_)
        for t in range(T_):
            a = (t // r_) * r_
            q[:, :, t] = 4 * zlit.rotate(zlit.rotate(k[:, a], ang[a]), ang[t], inverse=True)[:, None] + 0.3 * q[:, :, t]
    rho = [1e-3, 0.3, 3.0][trial % 3]
    e = torch.rand(T_, T_, generator=gen, dtype=DT)
    e = torch.maximum(e, e.T)
    e = (e - torch.diag(e.diagonal())) * rho / e.max()
    if trial % 4 == 0:
        e = rho * (1 - torch.eye(T_, dtype=DT))
    for (u, v) in [(r_ - 1, r_ - 1), (r_ - 1, r_ - 2), (r_ - 1, 2 * r_ - 1), (T_ - 1, 1)]:
        z, gq, gk = zlit.grads(q, k, Cc, e, u, v, r_)
        rk = math.sqrt(D_) / k.norm(dim=-1)
        # keys: bk is linear in max_a (r_a om_a); with om_a = 1/r_a on the relevant positions, sum_a |grad_a|/r_a <= bk(eps = 1)
        om_k = 1 / rk
        bk, _ = zlit.lemma_d_bounds(q, k, e, u, v, r_, om_k, torch.zeros(n, H_, T_, dtype=DT))
        worst_k = max(worst_k, ((gk.norm(dim=-1) * om_k).sum(-1) / bk).max().item())
        for h in range(H_):
            for pos in {u, v}:
                om_q = torch.zeros(n, H_, T_, dtype=DT)
                om_q[:, h, pos] = 1.0
                _, bq = zlit.lemma_d_bounds(q, k, e, u, v, r_, torch.zeros(n, T_, dtype=DT), om_q)
                worst_q = max(worst_q, (gq[:, h, pos].norm(dim=-1) / bq).max().item())
        other = torch.ones(T_, dtype=torch.bool)
        other[[u, v]] = False
        assert gq[:, :, other].abs().max() == 0
print(f"  max sum_a om_a |grad_k_a Z| / bk = {worst_k:.6f};  max |grad_q_(h,pos) Z| / bq = {worst_q:.6f}   (<= 1 required)")

print("== L-T (iv): on G, D = 64, H = 4, r = 4: Z2^T against the claimed pathwise bound")
r, D, H = 4, 64, 4
T = 2 * r
worst = 0.0
for trial in range(24):
    Cc = rc.rand_corr(T, gen, mix=[0.3, 0.7, 0.95][trial % 3])
    lam = torch.linalg.eigvalsh(Cc)[0].item()
    alpha = [0.2, 0.9][trial % 2]
    e = (1 - torch.eye(T, dtype=DT))
    if trial % 4 >= 2:
        e = e * torch.rand(T, T, generator=gen, dtype=DT)
        e = torch.maximum(e, e.T)
    e = e * alpha * lam / e.norm()
    rho = e.max().item()
    q, k = zlit.sample(Cc, 48, H, D, gen)
    if trial % 3 == 0:                                          # push every norm to the boundary of G (|x| = 4)
        q, k = 4 * q / q.norm(dim=-1, keepdim=True), 4 * k / k.norm(dim=-1, keepdim=True)
    onG = (q.norm(dim=-1).flatten(1).min(1).values >= 4 - 1e-12) & (k.norm(dim=-1).min(1).values >= 4 - 1e-12)
    Cinv = torch.linalg.inv(Cc)
    for (u, v) in [(3, 3), (3, 2), (3, 7), (7, 5)]:
        z, z2, pk, pq = zlit.z2t(q, k, Cc, e, u, v, r, alpha=alpha)
        omk, omq = zlit.omega(k, Cinv, e, alpha), zlit.omega(q, Cinv, e, alpha)
        rel = zlit.support(u, r) | zlit.support(v, r)
        bound = rho * ((107 + 144 * rho) * omk[:, rel].max(-1).values + (13.3 + 17.8 * rho) * (omq[:, :, u] + omq[:, :, v]).sum(1))
        bound_all = rho * ((107 + 144 * rho) * omk.max(-1).values + (13.3 + 17.8 * rho) * (omq[:, :, u] + omq[:, :, v]).sum(1))
        worst = max(worst, (z2 / bound)[onG].max().item())
print(f"  max Z2^T / bound on G (max_a over the positions of rows(u), (v) up to u, v): {worst:.6f}")
print(f"[{time.time() - t0:.0f}s]")
