"""Task 1: the split h = head-mean(h_K + h_Q) and the first-order Price integrand, against the referee's own oracle.

Oracle: exact L_delta by nested forward-mode jets along the eigen-directions of delta, all roles at once
(ref_common.oracle_h). Validated here independently by (reverse-mode Hessian) + (central differences).
"""
import importlib.util
import math
import pathlib
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ref_common as rc  # noqa: E402

DT = torch.float64


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


kcalc = load("kcalc", HERE.parent / "kcalc" / "kcalc.py")
qcalc = load("qcalc", HERE.parent / "qcalc" / "qcalc.py")


def price_form(x, C, delta, R, mask, H):
    """The problem statement's integrand of J, term by term (referee's own implementation), per head average.
    Returns dict of (T, T): expl, q, kcross, ksame_u (the last WITHOUT its u<->v copy)."""
    T, D = x.shape[1], x.shape[2]
    rD = math.sqrt(D)
    A = rc.attn(x, R, mask, H)
    k = x[H]
    kn = k.norm(dim=-1)
    kt = rD * torch.einsum('tij,tj->ti', R, k / kn[:, None])
    out = {n: torch.zeros(T, T, dtype=DT) for n in ("expl", "q", "kcross", "ksame_u")}
    eye = torch.eye(D, dtype=DT)
    for h in range(H):
        q = x[h]
        qn = q.norm(dim=-1)
        qt = rD * torch.einsum('tij,tj->ti', R, q / qn[:, None])
        a = A[h]
        Dv = torch.zeros(T, T, D, dtype=DT)
        g = torch.zeros(T, T, D, dtype=DT)
        for u in range(T):
            Pq = eye - torch.outer(q[u], q[u]) / qn[u]**2
            kbar = a[u] @ kt
            for s in range(T):
                Dv[u, s] = a[u, s] * (Pq @ (R[u].T @ (kt[s] - kbar))) / qn[u]
                Pk = eye - torch.outer(k[s], k[s]) / kn[s]**2
                g[u, s] = Pk @ (R[s].T @ qt[u]) / kn[s]
        ACA, CAt, AC = a @ C @ a.T, C @ a.T, a @ C
        out["expl"] += a @ delta @ a.T
        for u in range(T):
            for v in range(T):
                if u != v:
                    out["q"][u, v] += delta[u, v] * torch.einsum('sd,td,st->', Dv[u], Dv[v], C)
                kc, ks = 0.0, 0.0
                for aa in range(T):
                    for bb in range(T):
                        if aa == bb:
                            continue
                        m = C[aa, bb] - CAt[aa, v] - AC[u, bb] + ACA[u, v]
                        kc = kc + delta[aa, bb] * a[u, aa] * a[v, bb] * m * (g[u, aa] @ g[v, bb])
                        n = 2 * ACA[u, v] - CAt[aa, v] - CAt[bb, v]
                        ks = ks + 0.5 * delta[aa, bb] * a[u, aa] * a[u, bb] * n * (g[u, aa] @ g[u, bb])
                out["kcross"][u, v] += kc
                out["ksame_u"][u, v] += ks
    return {n: t / H for n, t in out.items()}


def validate_oracle():
    """L^2 F by an independent route: L F from the reverse-mode Hessian, then L of that by central differences."""
    r, D, H = 2, 4, 2
    T = 2 * r
    gen = torch.Generator().manual_seed(100)
    R, mask = rc.rope_mats(r, D), rc.causal(r)
    x = torch.randn(H + 1, T, D, generator=gen, dtype=DT)
    C, delta = rc.rand_corr(T, gen), rc.rand_sym0(T, gen)
    n = x.numel()
    Mfull = torch.zeros(H + 1, T, D, H + 1, T, D, dtype=DT)
    for rho in range(H + 1):
        for i in range(D):
            Mfull[rho, :, i, rho, :, i] = delta
    Mfull = Mfull.reshape(n, n)

    def LF_rev(y, u, v):
        f = lambda z: rc.F(z, C, R, mask, H)[u, v]
        Hs = torch.autograd.functional.hessian(f, y).reshape(n, n)
        return 0.5 * (Mfull * Hs).sum()

    lam, V = rc.directions(delta, H, D)
    worst1, worst2 = 0.0, 0.0
    fC = lambda y: rc.F(y, C, R, mask, H)
    LF = rc.L_apply(fC, delta, H, D)
    L2F = rc.L_apply(LF, delta, H, D)(x)
    LFx = LF(x)
    eps = 1e-3
    for (u, v) in [(1, 0), (1, 1), (3, 2), (1, 3), (3, 3)]:
        worst1 = max(worst1, abs(LF_rev(x, u, v) - LFx[u, v]).item())
        acc = 0.0
        f0 = LF_rev(x, u, v)
        for nidx in range(n):
            fp, fm = LF_rev(x + eps * V[nidx], u, v), LF_rev(x - eps * V[nidx], u, v)
            fp2, fm2 = LF_rev(x + 2 * eps * V[nidx], u, v), LF_rev(x - 2 * eps * V[nidx], u, v)
            d2 = (-fp2 + 16 * fp - 30 * f0 + 16 * fm - fm2) / (12 * eps**2)
            acc = acc + 0.5 * lam[nidx] * d2
        worst2 = max(worst2, abs(acc - L2F[u, v]).item() / max(1.0, abs(L2F[u, v]).item()))
        print(f"  oracle check ({u},{v}): L2F jets {L2F[u, v].item():+.10f}  hessian+FD {acc.item():+.10f}")
    print(f"oracle validation: |LF jets - LF reverse Hessian| max {worst1:.2e}; L2F jets vs FD-of-Hessian rel {worst2:.2e}")
    # a closed-form case: f = (sum_t c_t . x_t)^... use f(x) = prod over a pair <x_a, x_b>^2 for the key role
    a, b = 0, 3
    f = lambda y: ((y[H, a] * y[H, b]).sum() ** 2).reshape(1)
    # L f = delta_ab * sum_i d_ai d_bi (x_a.x_b)^2 = delta_ab (2 |x|.. ) : d_ai d_bi (s^2) = 2 x_bi x_ai + 2 s  -> sum_i = 2 s + 2 D s
    s = (x[H, a] * x[H, b]).sum()
    Lf_exact = delta[a, b] * (2 * s + 2 * D * s)
    L2_exact = delta[a, b] ** 2 * (2 + 2 * D) * D
    got1 = rc.L_apply(f, delta, H, D)(x)[0]
    got2 = rc.L_apply(rc.L_apply(f, delta, H, D), delta, H, D)(x)[0]
    print(f"closed form check: L f {got1.item():.12f} vs {Lf_exact.item():.12f};  L^2 f {got2.item():.12f} vs {L2_exact.item():.12f}")


def rel(a, b):
    scale = b.abs().max().item()
    ent = ((a - b).abs() / b.abs().clamp_min(1e-6 * scale)).max().item()
    return (a - b).abs().max().item() / scale, ent


def case(r, D, H, seed, xscale=1.0, dscale=1.0, tag="", singular=False):
    T = 2 * r
    gen = torch.Generator().manual_seed(seed)
    R, mask = rc.rope_mats(r, D), rc.causal(r)
    x = torch.randn(H + 1, T, D, generator=gen, dtype=DT) * xscale
    C = rc.rand_corr(T, gen, rank=2 if singular else None)
    delta = rc.rand_sym0(T, gen, dscale)
    q, k = x[:H], x[H]
    t0 = time.time()
    h = rc.oracle_h(x, C, delta, R, mask, H, chunk=64)
    hk, hq = kcalc.h_K(q, k, C, delta, r), qcalc.h_Q(q, k, C, delta, r)
    e_max, e_ent = rel(hk + hq, h)
    # role-split oracles
    kr, qr = [H], list(range(H))
    D_ = D
    fC = lambda y: rc.F(y, C, R, mask, H)
    fd = lambda y: rc.F(y, delta, R, mask, H)
    hK_or = rc.oracle_h(x, C, delta, R, mask, H, chunk=64, roles1=kr, roles2=kr) + 2 * rc.L_apply(fd, delta, H, D_, kr)(x)
    hQ_or = (rc.oracle_h(x, C, delta, R, mask, H, chunk=64, roles1=qr, roles2=qr)
             + 2 * rc.oracle_h(x, C, delta, R, mask, H, chunk=64, roles1=qr, roles2=kr)
             + 2 * rc.L_apply(fd, delta, H, D_, qr)(x))
    eK, eQ = rel(hk, hK_or), rel(hq, hQ_or) if hQ_or.abs().max() > 0 else (0.0, 0.0)
    split = (hK_or + hQ_or - h).abs().max().item() / h.abs().max().item()
    # cross-head terms L^{q_h} L^{q_h'} (h != h') must vanish for F = mean of per-head F^h
    diag = torch.arange(T)
    cross = torch.ones(T, T, dtype=torch.bool)
    cross[:r, :r] = False
    cross[r:, r:] = False
    sub = lambda mk: ((hk + hq - h).abs()[mk].max().item() / h.abs().max().item())
    # j
    jo = rc.oracle_j(x, C, delta, R, mask, H)
    pf = price_form(x, C, delta, R, mask, H)
    j_once = pf["expl"] + pf["q"] + pf["kcross"] + pf["ksame_u"] + pf["ksame_u"].T
    j_all = j_once + pf["expl"].T + pf["q"].T + pf["kcross"].T
    lkf = kcalc.LkF(q, k, C, delta, r)
    print(f"{tag} r={r} D={D} H={H} seed={seed} |x|scale={xscale} singularC={singular} max|h|={h.abs().max().item():.3e} "
          f"[{time.time() - t0:.1f}s]")
    print(f"   h vs h_K+h_Q: max-norm rel {e_max:.2e}, entrywise rel {e_ent:.2e}; diag part {sub(diag[:, None] == diag[None, :]):.2e}; "
          f"cross-row part {sub(cross):.2e}")
    print(f"   h_K vs key-role oracle {eK[0]:.2e}/{eK[1]:.2e}; h_Q vs query/mixed oracle {eQ[0]:.2e}/{eQ[1]:.2e}; "
          f"oracle K+Q vs full oracle {split:.2e}; max|diag h_Q oracle| {hQ_or.diagonal().abs().max().item():.2e}")
    print(f"   j oracle vs Price form (k-same exchanged only): {rel(j_once, jo)[0]:.2e};  if all four terms were exchanged: "
          f"{rel(j_all, jo)[0]:.2e};  kcalc.LkF vs kcross+ksame+ksame^T: {rel(lkf, pf['kcross'] + pf['ksame_u'] + pf['ksame_u'].T)[0]:.2e}")
    return e_max, e_ent


if __name__ == "__main__":
    R1, R2 = rc.rope_mats(3, 6), kcalc.rot_mats(3, 6)
    print("referee RoPE matrices vs engine rotary (kcalc.rot_mats):", (R1 - R2).abs().max().item(),
          " vs qcalc.rot_mats:", (R1 - qcalc.rot_mats(3, 6)).abs().max().item())
    validate_oracle()
    worst = (0.0, 0.0)
    cases = [(2, 4, 2, 1, 1.0, 1.0, False), (2, 4, 2, 2, 0.3, 1.0, False), (2, 6, 2, 3, 1.0, 1.0, False),
             (3, 4, 2, 4, 1.0, 1.0, False), (3, 4, 2, 5, 3.0, 0.5, False), (3, 6, 2, 6, 1.0, 1.0, False),
             (2, 4, 3, 7, 1.0, 1.0, False), (3, 4, 1, 8, 1.0, 1.0, False), (3, 6, 2, 9, 1.0, 1.0, True),
             (2, 8, 2, 10, 1.0, 1.0, False), (4, 4, 2, 11, 1.0, 1.0, False)]
    for (r, D, H, seed, xs, ds, sing) in cases:
        e = case(r, D, H, seed, xs, ds, singular=sing)
        worst = (max(worst[0], e[0]), max(worst[1], e[1]))
    print(f"WORST over cases: max-norm rel {worst[0]:.3e}, entrywise rel {worst[1]:.3e}")
