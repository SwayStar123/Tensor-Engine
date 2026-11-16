"""P114 §5: (5.1) and (5.2)-(5.4) on P83's network (block-0 W_up, SGD, eta = 1). E_s = (eta/n^2)|J_s|_F^2 =
(eta/n^2)|y_s|^2 |M_s|_F^2 per training/held-out column (p83decomp.tape_mats). Checks: E E_s^4 is bounded in n, and
(5.1)'s bound 4K(K+2)(K+4)(K+6) sup E E_s^4 is above the measured E|T|^4 (P83 summary.log). Prints J of (5.2)."""
import numpy as np
from scipy import special
from p83decomp import st, tape_mats

rng = np.random.default_rng(55)
K = st.K
nf = 0
ET4 = {64: 1.36e-06, 256: 4.01e-07, 1024: 2.81e-07}                 # P83 summary.log, tanh, E|T|^4
for n, tapes in ((64, 2000), (256, 400), (1024, 40)):
    E = []
    for _ in range(tapes):
        W0, U, D, R = st.draw(n, 1, rng)
        M, y0 = tape_mats((W0[0], [u[0] for u in U], [d[0] for d in D], R[0]))
        E.append(st.eta / n ** 2 * (y0 ** 2).sum(0) * (M ** 2).sum((1, 2)))
    E = np.array(E)
    E4 = (E ** 4).mean(0).max()
    bound = 4 * K * (K + 2) * (K + 4) * (K + 6) * E4
    ok = bound >= ET4[n]
    nf += not ok
    print(f"{'PASS' if ok else 'FAIL'}  n={n}: sup_s E E_s^4 = {E4:.3e}, (5.1) bound {bound:.3e} >= E|T|^4 {ET4[n]:.2e} "
          f"(loose x{bound / ET4[n]:.0f}); mean E_s {E.mean():.4f}")
m = lambda s: (2 ** (s / 2) * special.gamma((s + 1) / 2) / np.sqrt(np.pi)) ** (1 / s)
L, S, R, C, d, e, A, eta = 2, 1.0, 1.0, 1.0, 1, 0.1, 1.0, 1.0
q = 8 * (3 * L + 1)
Wc = 2 * S * np.sqrt(2 * (1 + R) * np.log(9)) + 4 * S * np.sqrt(q)
Dc = max(C * (1 + S ** d * m(d * q) ** d), 2 * S * m(q))
Pc = max(C * (1 + S ** d * m(d * q) ** d), S ** 2 * m(2 * q) ** 2)
J = A / np.sqrt(e) * max(np.sqrt(R) * Wc * Dc, R * Pc) * (1 + 2 * A / np.sqrt(e) * Wc ** 2 * Dc) ** (L - 1)
print(f"   (5.2) for tanh, L=2, e=0.1: W={Wc:.3g} D={Dc:.3g} P={Pc:.3g} J={J:.3e}; (5.4) bound "
      f"{4 * K * (K + 2) * (K + 4) * (K + 6) * eta ** 4 * J ** 8:.3e} vs measured E|T|^4 ~ 3e-7")
print(f"m4.py: {nf} FAIL")
