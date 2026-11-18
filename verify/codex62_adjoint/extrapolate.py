"""Certified-cubature node counts at T = 256 (worst pair t=256, s=255) for random and token Grams."""
import math
import numpy as np
from cubature import sol_params, astra_params

T, t, s = 256, 256, 255
rng = np.random.default_rng(0)
def joint(K, qq, rho):
    def C(r):
        E = np.eye(T)[:r] - np.concatenate([np.full(r, 1 / r), np.zeros(T - r)])[None]
        return E
    Et, Es = C(t), C(s)
    G = np.block([[qq / 64 * Et @ K @ Et.T, rho * qq / 64 * Et @ K @ Es.T],
                  [rho * qq / 64 * Es @ K @ Et.T, qq / 64 * Es @ K @ Es.T]])
    w, V = np.linalg.eigh(G)
    keep = w > 1e-10 * w.max()
    return V[:, keep] * np.sqrt(w[keep]), G
A0 = rng.standard_normal((T, T))
Krand = A0 @ A0.T / T
Krand *= T / np.trace(Krand)
tok = rng.integers(0, 64, T)
Ktok = (tok[:, None] == tok[None, :]).astype(float)
for name, K in (("rand", Krand), ("tok64", Ktok), ("identity", np.eye(T))):
    for qq in (8, 26):
        A, G = joint(K, qq, 0.5)
        sp = sol_params(A, G, t, s)
        ap = astra_params(A, t, s)
        la = sum(math.log10(2 * m + 1) for m in ap["M"])
        print(f"T=256 {name} |q|2={qq} r={sp['r']} sol: kappa={sp['kappa']} J={sp['J']} log10(nodes)={sp['r'] * math.log10(2 * sp['J'] + 1):.0f} | "
              f"astra: maxV={max(ap['V']):.2f} log10(nodes)={la:.0f}")
