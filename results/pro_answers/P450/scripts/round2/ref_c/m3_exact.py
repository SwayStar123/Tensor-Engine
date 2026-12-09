# Referee: Prop M3 for relu under sign descent, computed EXACTLY in the limit (given chi_l < 0, sign descent reads only
# sign chi): h and v move on the lattices G + tc Z, V + tb Z, so the row trajectory is constant on rectangles with
# G-breaks at j tc and V-breaks at j tb; integrate the Gaussian mass of each rectangle.  m_k = E[h_k - h_0].
import numpy as np
from scipy.special import ndtr
from math import sqrt, pi, comb
phi0 = 1 / sqrt(2 * pi)

def m_k(t, k, b=1.0, c=sqrt(2 / pi), s=1.0):
    K = k + 2
    gb = np.array([-np.inf] + [j * t * c for j in range(-K, K + 1)] + [np.inf])
    vb = np.array([-np.inf] + [j * t * b for j in range(-K, K + 1)] + [np.inf]) if b > 0 else np.array([-np.inf, 0, np.inf])
    def mid(a, z, step):
        if np.isinf(a): return z - step
        if np.isinf(z): return a + step
        return (a + z) / 2
    tot = 0.0
    for gl, gh in zip(gb[:-1], gb[1:]):
        pg = ndtr(gh / s) - ndtr(gl / s)
        G = mid(gl, gh, t * c * 0.5)
        for vl, vh in zip(vb[:-1], vb[1:]):
            pv = ndtr(vh) - ndtr(vl)
            V = mid(vl, vh, max(t * b, 1e-3) * 0.5)
            h, v = G, V
            for _ in range(k):   # chi < 0: dh = -tc sign(chi v psi'(h)) = +tc sign(v) 1[h>0]; dv = +tb sign(relu(h))
                hn = h + t * c * np.sign(v) * (h > 0)
                v = v + t * b * (h > 0)
                h = hn
            tot += pg * pv * (h - G)
    return tot
c = sqrt(2 / pi)
M = c * (phi0 + c * phi0 / 2)
print("M =", M)
for t in (0.05, 0.02, 0.005, 0.001):
    print(f"t={t}: " + "  ".join(f"m_{k}/t^2={m_k(t, k)/t**2:.5f} (C(k,2)M={comb(k, 2)*M:.5f})" for k in (2, 3, 4)))
print("b=0:", [round(m_k(0.01, k, b=0.0) / 0.01**2, 5) for k in (2, 3, 4)], "C(k,2) c^2 p(0)/2 =", [round(comb(k, 2) * c * c * phi0 / 2, 5) for k in (2, 3, 4)])
