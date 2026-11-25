"""Task 6: the assembled inequality (Theorem T / G2-B) by Monte Carlo at r = 2, T = 4, D = 12, H = 2.

For a centre C^ and a correlation matrix C' (Delta = C' - C^, e = |Delta| or e = rho (1 - I)):
   R_uv   := Att(C') - Att(C^) - J(C^)[Delta]            (common random numbers, 1.5e6 samples)
   I_uv   := Att(C') - Att(C^)
   EZ1    := E_{C^} Z1 (gap 1's Z without the widenings; referee's own implementation), checked >= |j| per sample
   S      := max over s in {0, 1/2, 1} of E_{C_s} Z2,  Z2 = Z2_K + Z2_Q  (provers' modules, both variants)
   V1*    := norm-only moment bound of Z2 at this D (statement formulas with y = D/chi^2_D, m = 1)
Checks  |R| <= S/2,  |I| <= EZ1 + S/2,  S <= V1*, and reports the slack factors.
usage: t6_assembled.py CASE   (CASE in far, near, sing, const)
"""
import math
import sys
import time

import mpmath as mp
import torch

import t2_price2 as t2
from t2_price2 import DT, D, H, T, R, mask, r, F_b, j_b, attn_b, sqrt_psd, kcalc, qcalc, rc


def Z1_b(x, C, e):
    """Gap 1's Z with the three widenings removed, batched: (1/H) sum_h (Phi_h(u,v) + Phi_h(v,u))."""
    A, qt, kt = attn_b(x)
    q, k = x[:, :H], x[:, H]
    qn, kn = q.norm(dim=-1), k.norm(dim=-1)
    uq, uk = q / qn[..., None], k / kn[..., None]
    kbar = torch.einsum('bhua,bai->bhui', A, kt)
    w = torch.einsum('uji,bhusj->bhusi', R, kt[:, None, None] - kbar[:, :, :, None])
    w = w - (w * uq[:, :, :, None]).sum(-1, keepdim=True) * uq[:, :, :, None]
    Dv = A[..., None] * w / qn[:, :, :, None, None]
    g = torch.einsum('aji,bhuj->bhuai', R, qt)
    g = (g - (g * uk[:, None, None]).sum(-1, keepdim=True) * uk[:, None, None]) / kn[:, None, None, :, None]
    ACA, CAt, AC = A @ C @ A.transpose(-1, -2), C @ A.transpose(-1, -2), A @ C
    T1 = A @ e @ A.transpose(-1, -2)
    T2 = e * torch.einsum('bhusd,bhvtd,st->bhuv', Dv, Dv, C).abs()
    m = (C[None, None, None, :, None, :] - CAt[:, :, None, :, :, None] - AC[:, :, :, None, None, :] + ACA[:, :, :, None, :, None])  # u a v b
    gg = torch.einsum('bhuad,bhvcd->bhuavc', g, g).abs()
    T3 = torch.einsum('ac,bhua,bhvc,bhuavc->bhuv', e, A, A, m.abs() * gg)
    n = 2 * ACA[:, :, :, :, None, None] - CAt.transpose(-1, -2)[:, :, None, :, :, None] - CAt.transpose(-1, -2)[:, :, None, :, None, :]  # u v a c
    ggu = torch.einsum('bhuad,bhucd->bhuac', g, g).abs()
    T4 = 0.5 * torch.einsum('ac,bhua,bhuc,bhuvac,bhuac->bhuv', e, A, A, n.abs(), ggu)
    Phi = T1 + T2 + T3 + T4
    return (Phi + Phi.transpose(-1, -2)).mean(1)


def Ey(p, d):
    return mp.mpf(d / 2)**p * mp.gamma(mp.mpf(d) / 2 - p) / mp.gamma(mp.mpf(d) / 2)


def V1star(rho, d, npos):
    """Norm-only bound of E Z2 (m = 1): kcalc Cor. 7(a) + qcalc Q7 at channel count d, with the best real p < d/2."""
    k3, t4 = 2 / math.sqrt(d), (d - 1) / d
    c4, b4 = 13 + 8 * k3 + t4, 31 + 14 * k3 + t4
    a0, a1 = 2 * c4 + b4, 4 * c4 + 4 * b4
    cb, cf2 = 1 / math.sqrt(d), (d - 1) / d
    cQQ, a2, a3 = (2 + math.sqrt(cf2))**2, 20 + 16 * cb + 2 * cf2, 38 + 40 * cb + 8 * cf2
    ps = [2 + 0.01 * i for i in range(int((d / 2 - 2) / 0.01))]
    mx = min(float((npos * Ey(p, d)) ** (1 / mp.mpf(p))) for p in ps)             # >= ||R*^2||_2 >= E R*^2, (.)^2 >= E R*^4
    K = rho**2 * (a0 + a1 * rho) * mx**2 + 16 * rho**2 * mx
    Q = rho**2 * (cQQ * (1 + rho) * float(Ey(2, d)) + (a2 + a3 * rho) * mx * float(Ey(1, d)) + 2 * float(Ey(1, d)))
    return K, Q


def run(Ch, C1, e, tag, gen, NZ=4000, NL=1500000, batch=20000):
    Dl = C1 - Ch
    rho = e.max().item()
    assert (Dl.abs() <= e + 1e-15).all()
    L0, L1 = sqrt_psd(Ch), sqrt_psd(C1)
    s1 = torch.zeros(4, T, T, dtype=DT)
    viol, n = 0.0, 0
    for i in range(0, NL, batch):
        z = torch.randn(batch, H + 1, T, D, generator=gen, dtype=DT)
        x0, x1 = torch.einsum('ab,nhbd->nhad', L0, z), torch.einsum('ab,nhbd->nhad', L1, z)
        inc = F_b(x1, C1) - F_b(x0, Ch)
        jb = j_b(x0, Ch, Dl)
        z1 = Z1_b(x0, Ch, e) if i < 200000 else None
        if z1 is not None:
            viol = max(viol, (jb.abs() - z1).max().item())
            s1[3] += z1.sum(0)
        rem = inc - jb
        s1[0] += rem.sum(0)
        s1[1] += inc.sum(0)
        s1[2] += (rem * rem).sum(0)
        n += batch
    Rm, Im, EZ1 = s1[0] / n, s1[1] / n, s1[3] / 200000
    Rse = ((s1[2] / n - Rm**2) / n).sqrt()
    out = {}
    for s in (0.0, 0.5, 1.0):
        Cs = Ch + s * Dl
        Ls = sqrt_psd(Cs)
        acc = torch.zeros(4, T, T, dtype=DT)
        sq = torch.zeros(T, T, dtype=DT)
        hmax = 0.0
        for i in range(NZ):
            x = torch.einsum('ab,hbd->had', Ls, torch.randn(H + 1, T, D, generator=gen, dtype=DT))
            zk, zq = kcalc.Z2_K(x[:H], x[H], Ch, e, r), qcalc.Z2_Q(x[:H], x[H], Ch, e, r)
            zkt, zqt = kcalc.Z2_K(x[:H], x[H], Ch, e, r, widen='entry'), qcalc.Z2_Q(x[:H], x[H], Ch, e, r, tight=True)
            habs = (kcalc.h_K(x[:H], x[H], Cs, Dl, r) + qcalc.h_Q(x[:H], x[H], Cs, Dl, r)).abs()
            hmax = max(hmax, (habs - zkt - zqt).max().item())
            acc += torch.stack([zk + zq, zkt + zqt, habs, zk])
            sq += (zk + zq)**2
        out[s] = (acc / NZ, (sq / NZ).sqrt(), hmax)
    S = torch.stack([out[s][0][0] for s in out]).max(0).values
    St = torch.stack([out[s][0][1] for s in out]).max(0).values
    Eh = torch.stack([out[s][0][2] for s in out]).max(0).values
    VK, VQ = V1star(rho, D, T)
    print(f"[{tag}] rho = {rho:.4f}, lambda_min(C^) = {torch.linalg.eigvalsh(Ch).min().item():.3f}, lambda_min(C') = {torch.linalg.eigvalsh(C1).min().item():.2e}")
    print(f"  pointwise: max (|j| - Z1) over 2e5 samples = {viol:.3e} (<= 0 required);  max (|h| - Z2[entry,tight]) over samples = "
          f"{max(out[s][2] for s in out):.3e} (<= 0 required)")
    print(f"  V1* (norm-only, D={D}, n={T} positions): K {VK:.4f} + Q {VQ:.4f} = {VK + VQ:.4f};  max_uv S = {S.max().item():.5f}  "
          f"(S <= V1*: {bool((S <= VK + VQ).all())})")
    print("   (u,v)    |R| (se)            S/2 [rho,fast]   S/2 [entry,tight]  sup_s E|h| /2   slack S/2|R|   |I|       EZ1      EZ1+S/2")
    ok1 = ok2 = True
    for (u, v) in [(1, 0), (1, 1), (3, 1), (3, 2), (3, 3), (2, 1)]:
        Rv, Sv = abs(Rm[u, v].item()), S[u, v].item()
        ok1 &= Rv <= Sv / 2 + 4 * Rse[u, v].item()
        ok2 &= abs(Im[u, v].item()) <= EZ1[u, v].item() + Sv / 2
        print(f"   ({u},{v})  {Rv:.5f} ({Rse[u, v].item():.5f})   {Sv / 2:.5f}         {St[u, v].item() / 2:.5f}          "
              f"{Eh[u, v].item() / 2:.5f}       {Sv / 2 / max(Rv, 1e-12):9.1f}    {abs(Im[u, v].item()):.5f}  {EZ1[u, v].item():.5f}  {EZ1[u, v].item() + Sv / 2:.5f}")
    # 1e-12: rounding floor (at a first position of a row F_uu = 1 exactly and the bound is exactly 0, but the computed
    # increment is ~1e-16); 4 Rse: Monte Carlo allowance
    okm = (Rm.abs() <= S / 2 + 4 * Rse + 1e-12) & (Im.abs() <= EZ1 + S / 2 + 4 * Rse + 1e-12)
    allok = bool(okm.all())
    for (u, v) in (~okm).nonzero().tolist():
        print(f"   FAILING ENTRY ({u},{v}): |R| {Rm[u, v].abs().item():.3e} S/2 {S[u, v].item() / 2:.3e} |I| {Im[u, v].abs().item():.3e} "
              f"EZ1 {EZ1[u, v].item():.3e} Rse {Rse[u, v].item():.3e}")
    strict = (~((Rm.abs() <= S / 2 + 4 * Rse) & (Im.abs() <= EZ1 + S / 2 + 4 * Rse))).nonzero().tolist()
    print(f"  entries failing without the 1e-12 rounding floor: {[(u, v, float(Im[u, v].abs()), float(EZ1[u, v] + S[u, v] / 2)) for u, v in strict]}")
    print(f"  all entries: |R| <= S/2 and |I| <= EZ1 + S/2: {allok};  E Z2 by s: " +
          ", ".join(f"s={s}: {out[s][0][0].max().item():.5f} (sqrt E Z2^2 {out[s][1].max().item():.5f})" for s in out))
    kshare = (out[0.0][0][3] / out[0.0][0][0].clamp_min(1e-300)).max().item()
    print(f"  share of Z2_K in E Z2 (max over entries): {kshare:.3f}")


if __name__ == "__main__":
    case = sys.argv[1]
    gen = torch.Generator().manual_seed({"far": 11, "near": 12, "sing": 13, "const": 14}[case])
    Ch = rc.rand_corr(T, gen, mix=0.6)
    t0 = time.time()
    if case == "far":            # an extreme Delta: C' another random correlation matrix
        C1 = rc.rand_corr(T, gen, mix=0.6)
        run(Ch, C1, (C1 - Ch).abs(), "far, e = |Delta|", gen)
    elif case == "near":         # small Delta: second-order scaling
        C1 = 0.92 * Ch + 0.08 * rc.rand_corr(T, gen, mix=0.6)
        run(Ch, C1, (C1 - Ch).abs(), "near, e = |Delta|", gen)
    elif case == "sing":         # C' singular (two perfectly correlated positions), so the segment ends on the boundary
        Gf = torch.randn(T, T + 2, generator=gen, dtype=DT)
        Gf = Gf / Gf.norm(dim=1, keepdim=True)
        Gf[1] = Gf[0]
        C1 = 0.7 * Ch + 0.3 * (Gf @ Gf.T)
        C1s = Gf @ Gf.T
        run(Ch, C1s, (C1s - Ch).abs(), "C' singular (C'_01 = 1), e = |Delta|", gen)
    else:                        # constant radii rho = max |Delta| (the box of Lemma A3)
        C1 = 0.8 * Ch + 0.2 * rc.rand_corr(T, gen, mix=0.6)
        rho = (C1 - Ch).abs().max()
        run(Ch, C1, rho * (1 - torch.eye(T, dtype=DT)), "constant e = max|Delta|", gen)
    print(f"[{time.time() - t0:.0f}s]")
