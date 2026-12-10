"""CE2 lemma (T4b): a row read of a mixed history (CLT-scale entry eps*a, training-scale entry b), a, b iid N(0,1).
D(eps) = E[(Q(eps a, b) - Q(0, b)) a] / eps by nested quadrature. Adam (beta1 > 0): D ~ 2 phi(0) a1/sqrt(b2) log(1/eps);
RMSProp (beta1 = 0) and Lion: D bounded. Bias-corrected weights for a 2-entry history."""
import numpy as np
from scipy import integrate, stats

pdf = stats.norm.pdf


def adam(b1, b2):
    a = np.array([b1, 1.0]) * (1 - b1) / (1 - b1 ** 2)
    w = np.array([b2, 1.0]) * (1 - b2) / (1 - b2 ** 2)
    return (lambda g1, g2: (a[0] * g1 + a[1] * g2) / np.sqrt(w[0] * g1 ** 2 + w[1] * g2 ** 2)), a, w


def lion(b1, b2):
    return lambda g1, g2: np.sign(b1 * (1 - b2) * g1 + (1 - b1) * g2)


def D(Q, eps):
    def inner(a):
        f = lambda b: (Q(eps * a, b) - Q(0.0, b)) * pdf(b)
        c = eps * abs(a)
        pts = [-50 * c, -c, 0.0, c, 50 * c]
        val = 0.0
        edges = [-12.0] + pts + [12.0]
        for lo, hi in zip(edges[:-1], edges[1:]):
            if hi > lo:
                val += integrate.quad(f, lo, hi, limit=200, epsabs=1e-14, epsrel=1e-10)[0]
        return val * a * pdf(a)
    return integrate.quad(inner, -9, 9, points=[0.0], limit=200, epsabs=1e-14)[0] / eps


if __name__ == "__main__":
    Qa, a, w = adam(0.9, 0.999)
    pred = 2 * pdf(0) * a[0] / np.sqrt(w[1])
    Qr, _, _ = adam(0.0, 0.999)
    Ql = lion(0.9, 0.99)
    print(f"Adam(0.9,0.999): predicted dD/dlog(1/eps) = {pred:.4f}")
    prev = None
    for k in range(2, 8):
        eps = 10.0 ** -k
        da, dr, dl = D(Qa, eps), D(Qr, eps), D(Ql, eps)
        inc = "" if prev is None else f"  Adam increment per decade / ln10 = {(da - prev) / np.log(10):.4f}"
        print(f"eps=1e-{k}: Adam D={da:8.4f}  RMSProp D={dr:8.5f}  Lion D={dl:8.4f}{inc}")
        prev = da
