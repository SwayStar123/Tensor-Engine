"""Sec 8.4: what eta^2 = E (f - P5 - c)^2 costs. Cancellation: eta^2 = E f^2 - 2 E f P5 + E P5^2 (+mean) with all three O(E f^2)."""
import math
import numpy as np
from headlaw import D, EPS, cov_C
from common import A_of, R_of
from tube_eta_lib import taylor_fn

T = 8; N = 100000; K = 5
C = cov_C(T); R, A = R_of(C, EPS), A_of(C, EPS)
mask = np.tril(np.ones((T, T), bool)); taylor = taylor_fn(T, mask)
rng = np.random.default_rng(5)
s = {k: 0.0 for k in ("f", "f2", "fP", "P2", "P", "h2", "h")}
done = 0
while done < N:
    B = 2000
    X = (A @ rng.standard_normal((B, T, D))) @ (A @ rng.standard_normal((B, T, D))).swapaxes(-1, -2) / D
    c = taylor(X)
    Rc = np.einsum("kbtu,uv->kbtv", c, R)
    S = np.zeros((K + 1, B, T, T))
    for i in range(K + 1):
        for j in range(K + 1 - i):
            S[i + j] += c[i] @ Rc[j].swapaxes(-1, -2)
    for sg in (1.0, -1.0):
        Z = np.where(mask, sg * X, -np.inf)
        P = np.exp(Z - Z.max(-1, keepdims=True)); P /= P.sum(-1, keepdims=True)
        f = (P @ R) @ P.swapaxes(-1, -2)
        p5 = sum(sg ** n * S[n] for n in range(K + 1))
        h = f - p5
        for k, v in (("f", f), ("f2", f * f), ("fP", f * p5), ("P2", p5 * p5), ("P", p5), ("h2", h * h), ("h", h)):
            s[k] = s[k] + v.sum(0) / 2
    done += B
m = {k: v / N for k, v in s.items()}
print("entry (t,s): E f^2, E f P5, E P5^2 (all O(1)), eta^2 = E h^2 - (E h)^2, E f^2/eta^2, digits needed for 20% eta")
for (t, u) in ((1, 1), (3, 1), (7, 3), (7, 7), (7, 0)):
    e2 = m["h2"][t, u] - m["h"][t, u] ** 2
    comb = m["f2"][t, u] - 2 * m["fP"][t, u] + m["P2"][t, u]
    print(f"  ({t},{u}): E f^2 {m['f2'][t, u]:.5f}, E fP5 {m['fP'][t, u]:.5f}, E P5^2 {m['P2'][t, u]:.5f}, eta^2 {e2:.3e}, combination {comb:.3e}, E f^2/eta^2 {m['f2'][t, u] / e2:.1e}; relative accuracy of each of the 3 moments needed for 40% on eta^2 ~ {0.4 * e2 / m['f2'][t, u]:.1e}")
print("count: f^2 -> degree-4 probabilities (the Psi moment itself); f P5 -> degree-2 probability times score polynomial degree <= 5; P5^2 -> score polynomial degree 10 "
      "(= q,k degree 20): pure Wick, no softmax denominators.")
