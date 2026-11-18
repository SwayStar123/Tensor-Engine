"""Answer 5.1 on the toy: one-row floor residuals -> cross-row bound |Omega_ts - A_ts| <= d_t b_s + b_t d_s + d_t d_s.
Reads xrow_mc_T{T}.npz (MC of every ingredient). Reports, for forward Omega and adjoint Psi = E[(p_t^T R p_s)^2]:
uniform-n max-entry relative bound vs actual |Omega - A|, the (2e+e^2) form, per-row adaptive n_t for tau = 1e-3,
the same with the certifiable delta majorants, and the vertex counts / tuple counts A_ts then needs."""
import sys
import math
import numpy as np
from common import check, summary

TAU = 1e-3
NS = (1, 2, 3, 4)


def load(T):
    z = np.load(f"xrow_mc_T{T}.npz")
    return {k: z[k] for k in z.files}


def analyse(T, z, kind):
    if kind == "fwd":
        Om, sOm = z["m_Om"], z["s_Om"]
        A = {n: z[f"m_A1_{n}"] for n in NS}
        sA = {n: z[f"s_A1_{n}"] for n in NS}
        d2 = {n: z[f"m_d1_{n}"] for n in NS}
        maj = {n: np.minimum(z[f"m_maj1x_{n}"], z[f"m_maj1r_{n}"]) for n in NS}     # max R = 1
        pdeg = 1
    else:
        Om, sOm = z["m_Psi"], z["s_Psi"]
        A = {n: z[f"m_A2_{n}"] for n in NS}
        sA = {n: z[f"s_A2_{n}"] for n in NS}
        d2 = {n: z[f"m_d2_{n}"] for n in NS}
        maj = {n: z[f"m_maj2r_{n}"] for n in NS}                                     # (p R p)^2 <= (max R)^2 = 1
        pdeg = 2
    b = np.sqrt(np.diag(Om))
    top = np.abs(Om).max()
    print(f"\n--- T={T} {kind}: max|entry| {top:.4f} (row {np.argmax(np.diag(Om))}), N={int(z['N'])} ---")
    out = {}
    for n in NS:
        d = np.sqrt(d2[n])
        Bd = np.outer(d, b) + np.outer(b, d) + np.outer(d, d)
        act = np.abs(Om - A[n])
        eps = (d / b).max()
        resolved = act > 3 * (sOm + sA[n])
        ratio = (act / Bd)[resolved].max() if resolved.any() else float("nan")
        print(f"  n={n}: eps_t = d_t/b_t max {eps:.2e} (row {np.argmax(d / b)}), median {np.median(d / b):.2e}; "
              f"max-entry bound/top {Bd.max() / top:.2e} (2e+e^2 = {2 * eps + eps * eps:.2e}); "
              f"actual max|Om-A|/top {act.max() / top:.2e}; max actual/bound on resolved entries {ratio:.3f}")
        check(f"T={T} {kind} n={n}: |Omega - A| <= bound (+3 se) on every entry", np.all(act <= Bd + 3 * (sOm + sA[n])),
              f"worst excess {(act - Bd - 3 * (sOm + sA[n])).max():.2e}")
        check(f"T={T} {kind} n={n}: max-entry bound <= (2e+e^2) max|entry|", Bd.max() <= (2 * eps + eps * eps) * top * (1 + 1e-12),
              f"{Bd.max():.3e} vs {(2 * eps + eps * eps) * top:.3e}")
        out[n] = (d, np.sqrt(maj[n]))
    for lab, which in (("MC delta", 0), ("certifiable majorant", 1)):
        nt = np.full(T, -1)
        for t in range(T):
            for n in NS:
                if out[n][which][t] * b.max() <= TAU * top / 2.05:
                    nt[t] = n
                    break
        ok = nt > 0
        dsel = np.array([out[nt[t]][which][t] if ok[t] else out[4][which][t] for t in range(T)])
        Bd = np.outer(dsel, b) + np.outer(b, dsel) + np.outer(dsel, dsel)
        hist = {n: int((nt == n).sum()) for n in NS}
        hist["none"] = int((~ok).sum())
        print(f"  adaptive n_t ({lab}, tau={TAU}): rows per n {hist}; first rows {nt[:8].tolist()}; "
              f"max-entry bound/top {Bd.max() / top:.2e}")
        if ok.all():
            # A_ts needs the mixed moments of degree (n_t-1)*pdeg, (n_s-1)*pdeg plus the numerator: vertex count and tuples
            ts = [(t, s) for t in range(T) for s in range(t)]
            nv = [pdeg * (nt[t] - 1) + pdeg * (nt[s] - 1) + 2 * pdeg for t, s in ts]
            tup = sum((t + 1) ** (pdeg * (nt[t] - 1) + pdeg) * (s + 1) ** (pdeg * (nt[s] - 1) + pdeg) for t, s in ts)
            print(f"    A_ts vertices per pair: max {max(nv)}, histogram {dict(zip(*np.unique(nv, return_counts=True)))}; "
                  f"direct tuples over all pairs per query node {tup:.3e}")
    return out


T = int(sys.argv[1])
z = load(T)
analyse(T, z, "fwd")
analyse(T, z, "adj")
summary()
