"""P129 section 7: RMS-normalisation derivatives and local majorants."""
import numpy as np
import mpmath as mp
from common import check, summary

rng = np.random.default_rng(7)
mp.mp.dps = 40


def Nmap(S, eps):
    a = np.diag(S) + eps
    return S / np.sqrt(np.outer(a, a))


def DN(S, H, eps):
    a = np.diag(S) + eps
    N = Nmap(S, eps)
    h = np.diag(H) / a
    return H / np.sqrt(np.outer(a, a)) - 0.5 * N * (h[:, None] + h[None, :])


def D2N(S, H, J, eps):
    a = np.diag(S) + eps
    N = Nmap(S, eps)
    sq = np.sqrt(np.outer(a, a))
    hH, hJ = np.diag(H) / a, np.diag(J) / a
    t1 = -H / (2 * sq) * (hJ[:, None] + hJ[None, :])
    t2 = -J / (2 * sq) * (hH[:, None] + hH[None, :])
    q = 0.75 * ((np.diag(H) * np.diag(J) / a ** 2)[:, None] + (np.diag(H) * np.diag(J) / a ** 2)[None, :]) \
        + (np.outer(np.diag(H), np.diag(J)) + np.outer(np.diag(J), np.diag(H))) / (4 * np.outer(a, a))
    return t1 + t2 + N * q


def ndiag_gap(S1, S2, eps):
    """|N_ii(S1) - N_ii(S2)| in extended precision (the gap is ~eps*E, below float64 cancellation)."""
    d1, d2 = np.diag(S1).astype(np.longdouble), np.diag(S2).astype(np.longdouble)
    return np.abs(d1 / (d1 + eps) - d2 / (d2 + eps)).astype(float)


def sym(M):
    return (M + M.T) / 2


n, eps = 4, 0.05
G = rng.standard_normal((n, n + 3)); S = G @ G.T / (n + 3)
H, J = sym(rng.standard_normal((n, n))), sym(rng.standard_normal((n, n)))

# exact (mpmath) derivatives of N_ij along S + sH + tJ
def Nmp(s, t, i, j):
    M = mp.matrix(S.tolist()) + s * mp.matrix(H.tolist()) + t * mp.matrix(J.tolist())
    ai, aj = M[i, i] + eps, M[j, j] + eps
    return M[i, j] / mp.sqrt(ai * aj)

dn = DN(S, H, eps); d2 = D2N(S, H, J, eps)
e1 = e2 = 0.0
for i in range(n):
    for j in range(n):
        m1 = mp.diff(lambda s: Nmp(s, 0, i, j), 0, 1)
        m2 = mp.diff(lambda s, t: Nmp(s, t, i, j), (0, 0), (1, 1))
        e1 = max(e1, abs(float(m1) - dn[i, j])); e2 = max(e2, abs(float(m2) - d2[i, j]))
check("7.1 DN vs mpmath derivative", e1 < 1e-12, f"max abs err {e1:.1e}")
check("7.1 D2N vs mpmath mixed second derivative", e2 < 1e-12, f"max abs err {e2:.1e}")
# controls: drop the N/2 term in DN; flip a sign in D2N
bad1 = DN(S, H, eps) + 0.5 * Nmap(S, eps) * (np.diag(H) / (np.diag(S) + eps))[:, None]
check("7.1 control DN missing a term fires", np.abs(bad1 - dn).max() > 1e-3 and np.abs(bad1 - dn).max() > 1e3 * e1, f"err {np.abs(bad1 - dn).max():.2e}")
check("7.1 control D2N (0.75 -> 0.5) fires", np.abs(D2N(S, H, J, eps) - (d2 - 0.25 * Nmap(S, eps) * ((np.diag(H) * np.diag(J) / (np.diag(S) + eps) ** 2)[:, None] + (np.diag(H) * np.diag(J) / (np.diag(S) + eps) ** 2)[None, :]))).max() > 1e-3, "")
# diagonal simplifications
ai = np.diag(S) + eps
check("7.1 diagonal DN_ii = eps H_ii / a_i^2", np.abs(np.diag(dn) - eps * np.diag(H) / ai ** 2).max() < 1e-14, f"{np.abs(np.diag(dn) - eps*np.diag(H)/ai**2).max():.1e}")
check("7.1 diagonal D2N_ii = -2 eps H_ii J_ii / a_i^3", np.abs(np.diag(d2) + 2 * eps * np.diag(H) * np.diag(J) / ai ** 3).max() < 1e-14, f"{np.abs(np.diag(d2) + 2*eps*np.diag(H)*np.diag(J)/ai**3).max():.1e}")
# finite-difference (float) cross-check as well
h = 1e-5
fd = (Nmap(S + h * H, eps) - Nmap(S - h * H, eps)) / (2 * h)
check("7.1 DN vs central finite difference", np.abs(fd - dn).max() < 1e-8, f"{np.abs(fd-dn).max():.1e}")

# ---------------------------------------------------------------- 7.2 majorants
def majorants(Sh, E, eps, H, J=None):
    ah = np.diag(Sh) + eps - np.diag(E)
    assert (ah > 0).all()
    sq = np.sqrt(np.outer(ah, ah))
    m = (np.abs(Sh) + E) / sq
    hH = np.abs(np.diag(H)) / ah
    dn_b = np.abs(H) / sq + 0.5 * m * (hH[:, None] + hH[None, :])
    dn_ctrl = np.abs(H) / sq                                    # control: drop N_ij/2 term
    out = [dn_b, dn_ctrl]
    if J is not None:
        hJ = np.abs(np.diag(J)) / ah
        q = 0.75 * ((hH * hJ)[:, None] + (hH * hJ)[None, :]) + (np.outer(np.abs(np.diag(H)), np.abs(np.diag(J))) + np.outer(np.abs(np.diag(J)), np.abs(np.diag(H)))) / (4 * np.outer(ah, ah))
        d2_b = np.abs(H) / (2 * sq) * (hJ[:, None] + hJ[None, :]) + np.abs(J) / (2 * sq) * (hH[:, None] + hH[None, :]) + m * q
        out.append(d2_b)
    return out

viol = viol_c = viol2 = tot = 0
worst_ratio = 0
viol_d = tot_d = 0
tight_d = 0
for trial in range(300):
    n = rng.integers(2, 7)
    G = rng.standard_normal((n, n + 2)); Sh = G @ G.T / (n + 2)
    eps = 10 ** rng.uniform(-6, -1)
    E = np.abs(sym(rng.standard_normal((n, n)))) * rng.uniform(0.01, 0.4) * np.sqrt(np.outer(np.diag(Sh), np.diag(Sh)))
    E = sym(E)
    E[np.diag_indices(n)] = np.minimum(np.diag(E), 0.6 * np.diag(Sh))
    H, J = sym(rng.standard_normal((n, n))), sym(rng.standard_normal((n, n)))
    b, bc, b2 = majorants(Sh, E, eps, H, J)
    for _ in range(60):
        mode = rng.integers(0, 3)
        if mode == 0:
            Sg = sym(rng.uniform(-1, 1, (n, n)))
        else:
            Sg = sym(rng.choice([-1.0, 1.0], (n, n)))
            Sg = np.triu(Sg) + np.triu(Sg, 1).T
        Sg = Sh + Sg * E                      # symmetric, |S - Sh| <= E (E symmetric)
        v = np.abs(DN(Sg, H, eps)); w = np.abs(D2N(Sg, H, J, eps))
        viol += (v > b * (1 + 1e-12) + 1e-300).sum(); viol_c += (v > bc * (1 + 1e-12)).sum(); viol2 += (w > b2 * (1 + 1e-12)).sum()
        tot += v.size
        worst_ratio = max(worst_ratio, (v / b).max())
        # diagonal estimate
        dgap = ndiag_gap(Sg, Sh, eps)
        ah = np.diag(Sh) + eps - np.diag(E)
        bd = eps * np.diag(E) / (ah * (np.diag(Sh) + eps))
        viol_d += (dgap > bd * (1 + 1e-9)).sum(); tot_d += n
    # tightness of the diagonal estimate at the lower corner S_ii = Sh_ii - E_ii
    Sg = Sh.copy(); Sg[np.diag_indices(n)] -= np.diag(E)
    dgap = ndiag_gap(Sg, Sh, eps)
    tight_d = max(tight_d, np.abs(dgap / (eps * np.diag(E) / ((np.diag(Sh) + eps - np.diag(E)) * (np.diag(Sh) + eps))) - 1).max())
check("7.2 DN majorant valid on random enclosures", viol == 0, f"{viol} violations / {tot} entries (300 enclosures x 60 samples); max |DN|/bound = {worst_ratio:.4f}")
check("7.2 control: drop N_ij/2 term fires", viol_c > 0, f"{viol_c} violations / {tot}")
check("7.2 D2N majorant valid on random enclosures", viol2 == 0, f"{viol2} violations / {tot}")
check("7.2 diagonal estimate valid", viol_d == 0, f"{viol_d} violations / {tot_d}; attained (equality) at the lower corner: max rel dev {tight_d:.1e}")
# control: diagonal estimate with a-hat instead of a-underline in the denominator fires
vc = 0
for trial in range(300):
    n = 3
    G = rng.standard_normal((n, n + 2)); Sh = G @ G.T / (n + 2); eps = 10 ** rng.uniform(-6, -1)
    E = np.diag(rng.uniform(0.01, 0.3, n) * np.diag(Sh))
    Sg = Sh - E
    dgap = ndiag_gap(Sg, Sh, eps)
    vc += (dgap > eps * np.diag(E) / (np.diag(Sh) + eps) ** 2 * (1 + 1e-12)).sum()
check("7.2 control diagonal estimate with a-hat^2 fires", vc > 0, f"{vc} violations / {300*3}")
# size comparison: simplified diagonal vs naive
S = Sh; eps = 1e-6
a = np.diag(S) + eps
naive = (np.abs(np.diag(S)) / a + 1) / a   # |H_ii|(1/a + N_ii/a) with N_ii ~ 1
simp = eps / a ** 2
print(f"diag derivative per unit H_ii: naive {naive[0]:.3e} vs simplified {simp[0]:.3e}, ratio {naive[0]/simp[0]:.2e}")
summary()
