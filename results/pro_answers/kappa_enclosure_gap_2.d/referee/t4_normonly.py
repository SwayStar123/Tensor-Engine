"""Task 4: the norm-only bounds (*K) (kcalc Thm 6) and (**) (qcalc Q6), on ALL of Omega (no event G).

(i)  lemma-level inequalities, adversarially (referee's own formulas / autograd Hessians):
       |<b|a|c>|_bar <= (2/sqrt D) r_a^2 r_b r_c,   |tr(Hess_a Hess_b)| <= ((D-1)/D) r_a^2 r_b^2,
       eta_u <= (2 + c_f) p_u^2,  ||B||_op <= c_beta p r,  ||B||_F <= c_f p r,  tau_u <= p_u^2,  alpha_u <= p_u.
(ii) gradient ascent of  Z2_K / bound_K(R_2)  and  Z2_Q / bound_Q  over X (directions and norms), the centre C^ (a
     correlation matrix, C^ = normalised G G^T, G free, any rank) and the target entry; constant and non-constant e.
     Bounds are recomputed here from the statement's constants. Final ratios use the provers' unmodified modules.
(iii) the same ratios when C^ is symmetric but NOT PSD (the bounds are not claimed there: shows where PSD is used).
usage: t4_normonly.py SEED BUDGET [r D H]
"""
import math
import pathlib
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ref_common as rc  # noqa: E402
from t1_split import kcalc, qcalc  # noqa: E402
from t3_majorant import qg, sym0  # noqa: E402

DT = torch.float64


def bound_K(rho, R2sq, D):
    """(*K) from the statement: rho^2 R2^4 (a0 + a1 rho) + 16 rho^2 R2^2, with R2sq = R_2^2."""
    k3, t4 = 2 / math.sqrt(D), (D - 1) / D
    c4, b4 = 13 + 8 * k3 + t4, 31 + 14 * k3 + t4
    return rho**2 * R2sq**2 * ((2 * c4 + b4) + (4 * c4 + 4 * b4) * rho) + 16 * rho**2 * R2sq


def bound_Q(rho, pu, pv, Rs2, D):
    """(**) per head from the statement; pu, pv = sqrt(D)/|q|, Rs2 = R*^2."""
    cb, cf2 = 1 / math.sqrt(D), (D - 1) / D
    cQQ = (2 + math.sqrt(cf2))**2
    a2, a3 = 20 + 16 * cb + 2 * cf2, 38 + 40 * cb + 8 * cf2
    return rho**2 * (cQQ * (1 + rho) * pu**2 * pv**2 + (a2 + a3 * rho) * Rs2 * pu * pv + 2 * pu * pv)


def norm_bounds(x, e, r, H):
    """Both bounds as (T, T): positions of row(u) + row(v)."""
    T, D = x.shape[1], x.shape[2]
    rho = e.max()
    rk = math.sqrt(D) / x[H].norm(dim=-1)                       # r_a
    p = math.sqrt(D) / x[:H].norm(dim=-1)                       # (H, T)
    row = torch.arange(T) // r
    BK, BQ = torch.zeros(T, T, dtype=DT), torch.zeros(T, T, dtype=DT)
    for u in range(T):
        for v in range(T):
            pos = (row == row[u]) | (row == row[v])
            rr = rk[pos]
            prod = rr[:, None] * rr[None, :]
            prod = prod - torch.diag(prod.diagonal())           # x != y
            BK[u, v] = bound_K(rho, prod.max(), D)
            if u != v:
                BQ[u, v] = sum(bound_Q(rho, p[h, u], p[h, v], (rr**2).max(), D) for h in range(H)) / H
    return BK, BQ


def lemma_level(gen, D, n=4000):
    """Adversarial random search + ascent of the two key-Hessian inequalities and the F-facts (own autograd)."""
    worst = dict(k3=0.0, t4=0.0)
    # bar bracket: |alpha|(|G_bc| + |N_ab||N_ac|) + beta_a(|G_ba||N_ac| + |N_ab||G_ac|) / (k3 r_a^2 r_b r_c)
    # with g_b, g_c arbitrary vectors of length <= r_b, r_c (worst case: free directions), g_a = P_a w / |k_a|, |w| = sqrt(D)
    par = torch.randn(n, 4, D, generator=gen, dtype=DT).requires_grad_(True)       # k_a, w, g_b dir, g_c dir
    opt = torch.optim.Adam([par], lr=0.05)
    for it in range(400):
        ka, w, ub, uc = par[:, 0], par[:, 1], par[:, 2], par[:, 3]
        na = ka / ka.norm(dim=-1, keepdim=True)
        w = math.sqrt(D) * w / w.norm(dim=-1, keepdim=True)
        ub, uc = ub / ub.norm(dim=-1, keepdim=True), uc / uc.norm(dim=-1, keepdim=True)
        kn = ka.norm(dim=-1)
        s = (w * na).sum(-1)
        ga = (w - s[:, None] * na) / kn[:, None]
        al, be = s / kn**2, 1 / kn
        dot = lambda a, b: (a * b).sum(-1)
        bar = al.abs() * (dot(ub, uc).abs() + dot(na, ub).abs() * dot(na, uc).abs()) \
            + be * (dot(ub, ga).abs() * dot(na, uc).abs() + dot(na, ub).abs() * dot(uc, ga).abs())
        ratio = bar / ((2 / math.sqrt(D)) * (D / kn**2))                             # r_b = r_c = 1 (unit g_b, g_c)
        worst["k3"] = max(worst["k3"], ratio.max().item())
        opt.zero_grad()
        (-torch.log(ratio).sum()).backward()
        opt.step()
    # tr(Hess_a Hess_b) with own autograd Hessians of s(k) = <w, k/|k|>
    def hess(k, w):
        return torch.autograd.functional.hessian(lambda z: (w * z).sum() / z.norm(), k)
    for i in range(300):
        ka, kb = torch.randn(2, D, generator=gen, dtype=DT)
        wa, wb = torch.randn(2, D, generator=gen, dtype=DT)
        if i % 3 == 0:                                                               # aligned: s = +-sqrt(D), nu = +-1
            wa, kb, wb = ka.clone(), ka * (1 if i % 2 else -1), ka.clone()
        if i % 3 == 1:
            wa = ka + 0.05 * wa
            wb = kb + 0.05 * wb
            kb = ka + 0.05 * kb
        wa, wb = math.sqrt(D) * wa / wa.norm(), math.sqrt(D) * wb / wb.norm()
        tr = (hess(ka, wa) * hess(kb, wb)).sum().abs().item()
        worst["t4"] = max(worst["t4"], tr / ((D - 1) / D * (D / ka.norm()**2) * (D / kb.norm()**2)).item())
    return worst


def f_facts(gen, r, D, H, n=40):
    """F4-F6 by own autograd: eta_u = sum_c ||hess_{q_u} A_uc||_F, B = d^2 s/dq dk."""
    T = 2 * r
    R, mask = rc.rope_mats(r, D), rc.causal(r)
    worst = dict(eta=0.0, Bop=0.0, BF=0.0, tau=0.0, alpha=0.0, eta_code=0.0)
    cf, cb = math.sqrt((D - 1) / D), 1 / math.sqrt(D)
    for i in range(n):
        x = torch.randn(2, T, D, generator=gen, dtype=DT)
        if i % 2:
            x = x * torch.exp(2 * torch.randn(2, T, 1, generator=gen, dtype=DT))
        if i % 4 >= 2:                                                               # peaked
            for t in range(T):
                x[0, t] = R[t].T @ R[(t // r) * r] @ x[1, (t // r) * r] * 3 + 0.1 * x[0, t]
        u = r - 1 + r * (i % 2)
        qu = x[0, u].clone()

        def Arow(q):
            y = x.clone()
            y = torch.cat([torch.cat([y[0, :u], q[None], y[0, u + 1:]])[None], y[1:]])
            return rc.attn(y, R, mask, 1)[0, u]
        Hs = torch.autograd.functional.jacobian(lambda q: torch.autograd.functional.jacobian(Arow, q, create_graph=True), qu)
        J = torch.autograd.functional.jacobian(Arow, qu)                              # (T, D): D_uc
        p_u = math.sqrt(D) / qu.norm()
        eta = Hs.reshape(T, -1).norm(dim=-1).sum().item()
        worst["eta"] = max(worst["eta"], eta / ((2 + cf) * p_u**2).item())
        A = Arow(qu)
        nz = A > 0
        tau = ((J[nz]**2).sum(-1) / A[nz]).sum().item()
        worst["tau"] = max(worst["tau"], tau / (p_u**2).item())
        worst["alpha"] = max(worst["alpha"], J.norm(dim=-1).sum().item() / p_u.item())
        geo = qcalc.geometry(x[:1], x[1], r)
        worst["eta_code"] = max(worst["eta_code"], abs(qcalc.frob_hess_A_sums(geo, 0)[u].item() - eta) / max(eta, 1e-300))
        a = (u // r) * r + int(torch.rand((), generator=gen).item() * r)
        ka = x[1, a].clone()

        def score(q, k):
            return math.sqrt(D) * ((R[u] @ (q / q.norm())) * (R[a] @ (k / k.norm()))).sum()
        B = torch.autograd.functional.jacobian(lambda q: torch.autograd.functional.jacobian(lambda k: score(q, k), ka, create_graph=True), qu)
        r_a = math.sqrt(D) / ka.norm()
        worst["Bop"] = max(worst["Bop"], (torch.linalg.matrix_norm(B, 2) / (cb * p_u * r_a)).item())
        worst["BF"] = max(worst["BF"], (B.norm() / (cf * p_u * r_a)).item())
    return worst


def ascend(which, gen, r, D, H, steps, rho, psd=True, const_e=True, u=None, v=None):
    T = 2 * r
    y = torch.randn(H + 1, T, D, generator=gen, dtype=DT).requires_grad_(True)
    lam = (torch.randn(H + 1, T, generator=gen, dtype=DT) * 0.5).requires_grad_(True)
    G = torch.randn(T, T + 2, generator=gen, dtype=DT).requires_grad_(True)
    S = torch.randn(T, T, generator=gen, dtype=DT).requires_grad_(True)
    e = torch.full((T, T), rho, dtype=DT)
    if not const_e:
        e = e * torch.rand(T, T, generator=gen, dtype=DT) * (torch.rand(T, T, generator=gen) > 0.3)
        e = torch.maximum(e, e.T)
    e = e - torch.diag(e.diagonal())
    opt = torch.optim.Adam([dict(params=[y], lr=0.03), dict(params=[lam], lr=0.05), dict(params=[G, S], lr=0.05)])
    best = (0.0, None)

    def centre():
        if psd:
            C = G @ G.T
            d = C.diagonal().sqrt()
            return C / d[:, None] / d[None, :]
        return torch.tanh(sym0(S)) + torch.eye(T, dtype=DT)

    for it in range(steps):
        x = torch.exp(lam)[..., None] * y
        Ch = centre()
        BK, BQ = norm_bounds(x, e, r, H)
        if which == "K":
            z, b = kcalc.Z2_K(x[:H], x[H], Ch, e, r), BK
        else:
            z, b = qg.Z2_Q(x[:H], x[H], Ch, e, r), BQ
        ratio = z[u, v] / b[u, v]
        opt.zero_grad()
        (-torch.log(ratio)).backward()
        opt.step()
        with torch.no_grad():
            lam.clamp_(-10, 10)
            if it % 10 == 9 or it == steps - 1:
                x = torch.exp(lam)[..., None] * y
                Ch = centre()
                BK, BQ = norm_bounds(x, e, r, H)
                if which == "K":
                    z, b = kcalc.Z2_K(x[:H], x[H], Ch, e, r), BK
                    alt = kcalc.Z2_K(x[:H], x[H], Ch, e, r, widen='entry')
                else:
                    z, b = qcalc.Z2_Q(x[:H], x[H], Ch, e, r), BQ
                    alt = qcalc.Z2_Q(x[:H], x[H], Ch, e, r, tight=True)
                rt = (z[u, v] / b[u, v]).item()
                # whole-matrix maximum too (other entries)
                full = torch.where(b > 0, z / b.clamp_min(1e-300), torch.zeros_like(z)).max().item()
                mono = torch.where(z > 0, alt / z.clamp_min(1e-300), torch.zeros_like(z)).max().item()
                if max(rt, full) > best[0]:
                    best = (max(rt, full), dict(x=x.clone(), Ch=Ch.clone(), e=e.clone(), lam_min=torch.linalg.eigvalsh(Ch).min().item(),
                                               mono=mono, norms=(x.norm(dim=-1).min().item(), x.norm(dim=-1).max().item())))
    return best


if __name__ == "__main__":
    seed, budget = int(sys.argv[1]), float(sys.argv[2])
    r, D, H = (int(a) for a in sys.argv[3:6]) if len(sys.argv) > 5 else (3, 6, 2)
    T = 2 * r
    gen = torch.Generator().manual_seed(seed)
    t0 = time.time()
    print(f"seed {seed} r={r} D={D} H={H}")
    for DD in (4, 6, 64):
        w = lemma_level(gen, DD)
        print(f"  lemma-level D={DD}: max |<b|a|c>|_bar / (k3 r_a^2 r_b r_c) = {w['k3']:.10f};  max |tr Hess Hess| / (t4 r_a^2 r_b^2) = {w['t4']:.10f}")
    w = f_facts(gen, r, D, 1)
    print(f"  F-facts (own autograd, D={D}): eta_u/((2+c_f)p^2) {w['eta']:.6f}; tau_u/p^2 {w['tau']:.6f}; alpha_u/p {w['alpha']:.6f}; "
          f"||B||_op/(c_beta p r) {w['Bop']:.10f}; ||B||_F/(c_f p r) {w['BF']:.10f}; qcalc eta vs autograd rel {w['eta_code']:.2e}")
    worst = {}
    n = 0
    while time.time() - t0 < budget:
        which = "KQ"[n % 2]
        psd = (n // 2) % 5 != 4
        rho = [1e-3, 0.1, 1.0, 10.0][(n // 2) % 4]
        const_e = (n // 8) % 3 != 2
        ru = torch.rand(3, generator=gen)
        kind = (n // 2) % 3
        if kind == 0 and which == "K":
            u = v = r - 1 + r * int(ru[0] * 2)
        elif kind == 1:
            u, v = r - 1, r - 2
        else:
            u, v = r - 1, 2 * r - 1
        best = ascend(which, gen, r, D, H, 80, rho, psd, const_e, u, v)
        key = (which, "PSD correlation C^" if psd else "non-PSD C^ (not claimed)")
        n += 1
        if best[1] is None:
            continue
        info = (f"rho={rho} const_e={const_e} (u,v)=({u},{v}) lambda_min(C^)={best[1]['lam_min']:.3f} norms in "
                f"[{best[1]['norms'][0]:.2e},{best[1]['norms'][1]:.2e}] run={n}")
        if best[0] > worst.get(key, (0.0, ""))[0]:
            worst[key] = (best[0], info)
        mk = (which, "alt/base (entry<=rho, tight<=fast)")
        if best[1]["mono"] > worst.get(mk, (0.0, ""))[0]:
            worst[mk] = (best[1]["mono"], info)
        if psd and best[0] > 1 + 1e-9:
            print(f"*** VIOLATION of the norm-only bound {which}: ratio {best[0]:.10f} {info}")
            torch.save(best[1], HERE / f"t4_counter_{which}_s{seed}_n{n}.pt")
    print(f"runs {n} in {time.time() - t0:.0f}s")
    for key in sorted(worst):
        print(f"  Z2_{key[0]} / norm-only bound, {key[1]}: max ratio {worst[key][0]:.8f}   at {worst[key][1]}")
