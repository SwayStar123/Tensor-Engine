"""Task 2: second-order Price identity and Theorem T end to end, by Monte Carlo (r = 2, T = 4, D = 12, H = 2).

A. Pointwise at s = 1/2 (PD segment): exact pathwise d/ds, d^2/ds^2 of F(chol(C_s) Z; C_s) (forward-mode through the
   Cholesky factor) against j and h at the same samples (paired z-scores).  E h is the head-mean of the provers'
   h_K + h_Q, which t1_split.py validated against the referee's oracle to 1e-14.
B. Theorem T, integrated: Att(C_1) - Att(C_0) - E_{C_0} j  =  int_0^1 (1-s) E_{C_s} h ds, for a PD C_0 and for a
   SINGULAR C_0 (two perfectly correlated positions; one case in-row, one cross-row).
D = 12 so that h has a finite variance even at perfect correlation (|k|^-8 integrable iff D > 8).
usage: t2_price2.py pdA|pdB|same|cross|anti [N]   (logs t2_price2_<case>.log)
"""
import math
import pathlib
import sys
import time

import torch
from torch.func import jvp

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ref_common as rc  # noqa: E402
from t1_split import kcalc, qcalc  # noqa: E402

DT = torch.float64
r, D, H = 2, 12, 2
T = 2 * r
R, mask = rc.rope_mats(r, D), rc.causal(r)
iu = torch.triu_indices(T, T)


def h_fast(x, C, delta):
    return kcalc.h_K(x[:H], x[H], C, delta, r) + qcalc.h_Q(x[:H], x[H], C, delta, r)


def j_fast(x, C, delta):
    """j = F(delta) + q-term + L^k F(C) (Price form of the problem; equal to the oracle, checked in main)."""
    geo = qcalc.geometry(x[:H], x[H], r, second=False)
    A, Dv = geo['A'], geo['Dv']
    expl = torch.einsum('hua,ab,hvb->uv', A, delta, A) / H
    qt = delta * torch.einsum('husd,hvtd,st->uv', Dv, Dv, C) / H
    return expl + qt + kcalc.LkF(x[:H], x[H], C, delta, r)


def sqrt_psd(C):
    lam, W = torch.linalg.eigh(C)
    return W * lam.clamp_min(0).sqrt()[None, :]


def zs(d):
    """per-entry z-scores of the mean of d (N, T, T) over the upper triangle."""
    m, se = d.mean(0), d.std(0) / d.shape[0]**0.5
    z = (m / se)[iu[0], iu[1]]
    return z[torch.isfinite(z)]


def summ(name, z):
    print(f"   {name}: entries {z.numel()}  mean z {z.mean().item():+.2f}  rms z {z.pow(2).mean().sqrt().item():.2f}  "
          f"max |z| {z.abs().max().item():.2f}")


def attn_b(x):
    """Batched A (B, H, T, T) for x (B, H + 1, T, D); also returns qt (B,H,T,D), kt (B,T,D)."""
    rD = math.sqrt(D)
    xh = x / (x * x).sum(-1, keepdim=True).sqrt()
    qt = rD * torch.einsum('tij,bhtj->bhti', R, xh[:, :H])
    kt = rD * torch.einsum('tij,btj->bti', R, xh[:, H])
    w = torch.exp(torch.einsum('bhui,bai->bhua', qt, kt) / rD) * mask
    return w / w.sum(-1, keepdim=True), qt, kt


def F_b(x, M):
    A = attn_b(x)[0]
    return torch.einsum('bhua,ac,bhvc->buv', A, M, A) / H


def j_b(x, C, delta):
    """Batched Price integrand of J (the problem's form; k-same term with its u<->v copy, the others once)."""
    A, qt, kt = attn_b(x)
    q, k = x[:, :H], x[:, H]
    qn, kn = q.norm(dim=-1), k.norm(dim=-1)
    uq, uk = q / qn[..., None], k / kn[..., None]
    kbar = torch.einsum('bhua,bai->bhui', A, kt)
    w = torch.einsum('uji,bhusj->bhusi', R, kt[:, None, None] - kbar[:, :, :, None])
    w = w - (w * uq[:, :, :, None]).sum(-1, keepdim=True) * uq[:, :, :, None]
    Dv = A[..., None] * w / qn[:, :, :, None, None]
    g = torch.einsum('aji,bhuj->bhuai', R, qt)
    g = g - (g * uk[:, None, None]).sum(-1, keepdim=True) * uk[:, None, None]
    P = A[..., None] * g / kn[:, None, None, :, None]
    ACA, CAt, AC = A @ C @ A.transpose(-1, -2), C @ A.transpose(-1, -2), A @ C
    expl = A @ delta @ A.transpose(-1, -2)
    qterm = delta * torch.einsum('bhusd,bhvtd,st->bhuv', Dv, Dv, C)
    dP = torch.einsum('ac,bhvcd->bhvad', delta, P)
    kc = (torch.einsum('bhuad,bhvcd,ac->bhuv', P, P, delta * C)
          - torch.einsum('bhuad,bhvad,bhav->bhuv', P, dP, CAt)
          - torch.einsum('bhucd,bhvcd,bhuc->bhuv', dP, P, AC)
          + ACA * torch.einsum('bhuad,bhvad->bhuv', P, dP))
    Sa = torch.einsum('bhuad,bhuad->bhua', P, dP)
    ks = ACA * Sa.sum(-1)[..., None] - torch.einsum('bhua,bhav->bhuv', Sa, CAt)
    return (expl + qterm + kc + ks + ks.transpose(-1, -2)).mean(1)


def part_A(C0, Dl, N, gen, NP=1000000, batch=20000):
    s0 = torch.tensor(0.5, dtype=DT)
    Cs = C0 + 0.5 * Dl
    Ls = torch.linalg.cholesky(Cs)
    one = torch.ones((), dtype=DT)

    def pathwise(Z):
        def phi(s):
            Ct = C0 + s * Dl
            return F_b(torch.einsum('ab,nhbd->nhad', torch.linalg.cholesky(Ct), Z), Ct)
        return jvp(lambda s: jvp(phi, (s,), (one,))[1], (s0,), (one,))

    acc = torch.zeros(4, T, T, dtype=DT)
    for i in range(0, NP, batch):
        Z = torch.randn(batch, H + 1, T, D, generator=gen, dtype=DT)
        p1, p2 = pathwise(Z)
        jb = j_b(torch.einsum('ab,nhbd->nhad', Ls, Z), Cs, Dl)
        acc += torch.stack([(p1 - jb).sum(0), ((p1 - jb)**2).sum(0), p2.sum(0), (p2**2).sum(0)])
    m1, m2 = acc[0] / NP, acc[2] / NP
    v1, v2 = (acc[1] / NP - m1**2) / NP, (acc[3] / NP - m2**2) / NP
    X = torch.einsum('ab,nhbd->nhad', Ls, torch.randn(N, H + 1, T, D, generator=gen, dtype=DT))
    hk2, hk1, hq = [], [], []
    for i in range(N):
        a, b = kcalc.h_K(X[i, :H], X[i, H], Cs, Dl, r, parts=True)
        hk2.append(a)
        hk1.append(b)
        hq.append(qcalc.h_Q(X[i, :H], X[i, H], Cs, Dl, r))
    hk2, hk1, hq = map(torch.stack, (hk2, hk1, hq))
    hs = hk2 + 2 * hk1 + hq
    ok = (v2 > 1e-20)[iu[0], iu[1]]

    def z_of(alt):
        return ((m2 - alt.mean(0)) / (v2 + alt.var(0) / N).sqrt())[iu[0], iu[1]][ok]
    print(f"  A. pointwise at s=1/2: pathwise N={NP}, h N={N}; max |mean h| {hs.mean(0).abs().max().item():.5f}")
    summ("d/ds pathwise - j (paired)  ", (m1 / v1.sqrt())[iu[0], iu[1]][(v1 > 1e-20)[iu[0], iu[1]]])
    summ("d2/ds2 pathwise - E h       ", z_of(hs))
    summ("  [power] - E(h_K only)     ", z_of(hk2 + 2 * hk1))
    summ("  [power] 2LkF(delta) once  ", z_of(hs - hk1))
    summ("  [power] - 0.9 E h         ", z_of(0.9 * hs))
    summ("  [power] vs 0              ", (m2 / v2.sqrt())[iu[0], iu[1]][ok])
    for (u, v) in [(1, 0), (1, 1), (3, 1), (3, 2), (3, 3)]:
        print(f"     ({u},{v})  pathwise d2 {m2[u, v].item():+.5f} +- {v2[u, v].sqrt().item():.5f}   "
              f"E h {hs[:, u, v].mean().item():+.5f} +- {(hs[:, u, v].std() / N**0.5).item():.5f}")


def part_B(C0, C1, N, gen, tag, NL=1500000, batch=20000):
    Dl = C1 - C0
    L0, L1 = sqrt_psd(C0), sqrt_psd(C1)
    s1, s2, n = 0.0, 0.0, 0
    for i in range(0, NL, batch):
        z = torch.randn(batch, H + 1, T, D, generator=gen, dtype=DT)
        x0, x1 = torch.einsum('ab,nhbd->nhad', L0, z), torch.einsum('ab,nhbd->nhad', L1, z)
        a = F_b(x1, C1) - F_b(x0, C0) - j_b(x0, C0, Dl)
        s1, s2, n = s1 + a.sum(0), s2 + (a * a).sum(0), n + batch
    ml = s1 / n
    vl = (s2 / n - ml**2) / n
    rhs = []
    for i in range(N):
        s = 1 - math.sqrt(torch.rand((), generator=gen, dtype=DT).item())
        Cs = C0 + s * Dl
        z2 = torch.randn(H + 1, T, D, generator=gen, dtype=DT)
        xs = torch.einsum('ab,hbd->had', sqrt_psd(Cs), z2)
        rhs.append(0.5 * h_fast(xs, Cs, Dl))
    rhs = torch.stack(rhs)
    mr = rhs.mean(0)
    se = (vl + rhs.var(0) / N).sqrt()
    ok = (vl > 1e-20)[iu[0], iu[1]]
    print(f"  B[{tag}] Theorem T, N_lhs={n}, N_rhs={N}: lambda_min(C0) {torch.linalg.eigvalsh(C0).min().item():.2e}, "
          f"max|Delta| {Dl.abs().max().item():.3f}")
    print(f"   remainder Att(C1)-Att(C0)-J(C0)[Delta]: max |mean| {ml.abs().max().item():.5f}")
    print(f"   int (1-s) E h ds: max |mean| {mr.abs().max().item():.5f}; heaviest sample share of sum|.| "
          f"{(rhs.abs().max(0).values / rhs.abs().sum(0).clamp_min(1e-300)).max().item():.3f}")
    summ("remainder - int (1-s) E h   ", ((ml - mr) / se)[iu[0], iu[1]][ok])
    summ("  [power] remainder vs 0    ", (ml / vl.sqrt())[iu[0], iu[1]][ok])
    summ("  [power] remainder - 2 x   ", ((ml - 2 * mr) / se)[iu[0], iu[1]][ok])
    summ("  [power] remainder - 0.9 x ", ((ml - 0.9 * mr) / se)[iu[0], iu[1]][ok])
    for (u, v) in [(1, 0), (1, 1), (3, 1), (3, 2), (3, 3)]:
        print(f"     ({u},{v})  lhs {ml[u, v].item():+.5f} +- {vl[u, v].sqrt().item():.5f}   "
              f"rhs {mr[u, v].item():+.5f} +- {(rhs[:, u, v].std() / N**0.5).item():.5f}")


def singular_case(kind, gen):
    a, b, sign = {"same": (0, 1, 1.0), "cross": (1, 3, 1.0), "anti": (2, 3, -1.0)}[kind]
    Gf = torch.randn(T, T + 2, generator=gen, dtype=DT)
    Gf = Gf / Gf.norm(dim=1, keepdim=True)
    Gf[b] = sign * Gf[a]
    return Gf @ Gf.T, f"singular C0: C_{a}{b} = {sign:+.0f}"


if __name__ == "__main__":
    which = sys.argv[1]
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 12000
    gen = torch.Generator().manual_seed(2024)
    C0 = rc.rand_corr(T, gen, mix=0.6)
    C1 = rc.rand_corr(T, gen, mix=0.6)
    Dl = C1 - C0
    x = torch.randn(H + 1, T, D, generator=gen, dtype=DT)
    print("fast j vs oracle j:", (j_fast(x, C0, Dl) - rc.oracle_j(x, C0, Dl, R, mask, H)).abs().max().item(),
          "  batched j vs oracle j:", (j_b(x[None], C0, Dl)[0] - rc.oracle_j(x, C0, Dl, R, mask, H)).abs().max().item(),
          "  fast h vs oracle h:", (h_fast(x, C0, Dl) - rc.oracle_h(x, C0, Dl, R, mask, H, chunk=64)).abs().max().item())
    t0 = time.time()
    if which in ("pdA", "pdB"):
        print(f"PD segment: lambda_min C0 {torch.linalg.eigvalsh(C0).min().item():.3f}, C1 {torch.linalg.eigvalsh(C1).min().item():.3f}")
        part_A(C0, Dl, N, gen) if which == "pdA" else part_B(C0, C1, N, gen, "PD C0")
    else:
        gen = torch.Generator().manual_seed({"same": 31, "cross": 32, "anti": 33}[which])
        Cs0, tag = singular_case(which, gen)
        print("C0 =", Cs0)
        part_B(Cs0, C1, N, gen, tag)
    print(f"  [{time.time() - t0:.0f}s]")
