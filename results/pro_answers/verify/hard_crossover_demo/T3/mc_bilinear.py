"""Theorem B check: E||J sign(J'E X) X'||^2 for iid Gaussian readout columns J_i ~ N(0, Lam) (V-dim) and iid
Gaussian input columns xi_j ~ N(0, S) (P-dim), against
    m n Ta + m n (n-1) Tb + m (m-1) n Tc + m (m-1) n (n-1) Td
with Ta..Td low-dimensional Gaussian expectations (evaluated by an independent sample), and against the
three-count closed form (ratio-of-traces approximations).  Nothing fitted."""
import math
import sys
import numpy as np

C2 = 2 / math.pi


def setup(V, P, vocab_in, rho, aniso, seed):
    r = np.random.default_rng(seed)
    tok = r.integers(0, vocab_in, P)
    S = (tok[:, None] == tok[None, :]).astype(float) * (1 - rho) + rho          # collisions + shared share
    y = r.integers(0, V, P)
    E = np.full((V, P), 1.0 / V)
    E[y, np.arange(P)] -= 1.0
    lam = np.exp(aniso * r.standard_normal(V))                                  # readout covariance spectrum
    lam /= lam.mean()
    return S, E, lam


def terms(S, E, lam, n_s, seed):
    """Ta, Tb, Tc, Td by an independent Gaussian sample of one readout column / one input column."""
    r = np.random.default_rng(seed)
    V, P = E.shape
    Ls = np.linalg.cholesky(S + 1e-12 * np.eye(P))
    M = E @ S @ E.T
    J = r.standard_normal((n_s, V)) * np.sqrt(lam)
    SEJ = J @ E @ S                                                             # rows: S E' J
    Tb = C2 * np.mean((J ** 2).sum(1) * (SEJ ** 2).sum(1) / np.einsum("iv,vw,iw->i", J, M, J))
    xi = r.standard_normal((n_s, P)) @ Ls.T
    t = xi @ E.T
    q = (t ** 2 * lam).sum(1)
    Tc = C2 * np.mean((xi ** 2).sum(1) * ((t * lam) ** 2).sum(1) / q)
    mean = np.einsum("sv,sp->vp", t * lam / np.sqrt(q)[:, None], xi) / n_s
    Td = C2 * (mean ** 2).sum()
    Td_se = None
    Ta = lam.sum() * np.trace(S)
    return Ta, Tb, Tc, Td


def counts(S, E, lam):
    """Closed (trace-ratio) counts: 1/P_eff, 1/V_eff, 1/Q_eff."""
    V, P = E.shape
    M = E @ S @ E.T
    ES = E @ S
    trL, trS = lam.sum(), np.trace(S)
    lamM = (lam * np.diag(M)).sum()
    inv_p = (trL * (lam[:, None] * ES ** 2).sum() + 2 * ((lam ** 2)[:, None] * ES ** 2).sum()) / (lamM * trL * trS)
    inv_v = ((lam ** 2) * np.diag(M)).sum() / (lamM * trL)
    inv_q = ((lam[:, None] * ES) ** 2).sum() / (lamM * trL * trS)
    return inv_p, inv_v, inv_q


def mc(S, E, lam, m, n, reps, seed):
    r = np.random.default_rng(seed)
    V, P = E.shape
    Ls = np.linalg.cholesky(S + 1e-12 * np.eye(P))
    out = np.empty(reps)
    for k in range(reps):
        J = r.standard_normal((V, m)) * np.sqrt(lam)[:, None]
        X = Ls @ r.standard_normal((P, n))
        U = np.sign(J.T @ E @ X)
        out[k] = ((J @ U @ X.T) ** 2).sum()
    return out.mean(), out.std(ddof=1) / math.sqrt(reps)


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    for label, V, P, vin, rho, aniso in (("isotropic readout, collisions", 64, 48, 24, 0.0, 0.0),
                                         ("isotropic, shared share .3", 64, 48, 24, 0.3, 0.0),
                                         ("anisotropic readout", 64, 48, 24, 0.1, 0.8),
                                         ("V < P", 16, 96, 1000, 0.0, 0.0)):
        S, E, lam = setup(V, P, vin, rho, aniso, 1)
        Ta, Tb, Tc, Td = terms(S, E, lam, 400000, 2)
        ip, iv, iq = counts(S, E, lam)
        print(f"\n## {label}: V={V} P={P}  quadrature P_eff={C2*Ta/Tb:.2f} V_eff={C2*Ta/Tc:.2f} Q_eff={C2*Ta/Td:.1f}"
              f" | trace-ratio P_eff={1/ip:.2f} V_eff={1/iv:.2f} Q_eff={1/iq:.1f}")
        print("m n | MC mean-square/(m n Ta) ± se | 4-term law (quadrature) | 3-count closed form | pieces a b c d")
        for m, n in ((8, 8), (16, 64), (64, 16), (64, 64), (32, 256), (256, 32), (256, 256), (512, 512)):
            got, se = mc(S, E, lam, m, n, reps, 10 + m + n)
            a, b, c, d = m * n * Ta, m * n * (n - 1) * Tb, m * (m - 1) * n * Tc, m * (m - 1) * n * (n - 1) * Td
            closed = 1 + C2 * (n - 1) * ip + C2 * (m - 1) * iv + C2 * (m - 1) * (n - 1) * iq
            print(f"{m:4d} {n:4d} | {got/a:8.4f} ± {se/a:.4f} | {(a+b+c+d)/a:8.4f} | {closed:8.4f} | "
                  f"1 {b/a:.3f} {c/a:.3f} {d/a:.3f}")
