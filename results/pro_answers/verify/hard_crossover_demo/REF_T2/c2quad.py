"""Referee: exact two-time quadrature for stationary Adam autocovariance R(l) = E[u_s u_{s+l}] (r = 0, eps = 0)
and c2 = R(0) + 2 sum_{l>=1} R(l).

R(l) = (1/pi) int int (t t')^-1/2 sum_k p_k p_{k+l} (1+2a_k)^-1 prod_k (1+2a_k)^-1/2 prod_{k'<l} (1+2t'b_k')^-1/2,
a_k = t b_k + t' b_{k+l}.
"""
import sys
import numpy as np

B1, B2 = 0.9, 0.95
K = 700
k = np.arange(K + 400)
p = (1 - B1) * B1**k
b = (1 - B2) * B2**k
NG = int(sys.argv[1]) if len(sys.argv) > 1 else 200
x = np.linspace(-45, 28, NG)
h = x[1] - x[0]
t = np.exp(x)


def R(l):
    tot = 0.0
    pre = np.zeros(NG) if l == 0 else 0.5 * np.sum(np.log1p(2 * np.outer(t, b[:l])), axis=1)  # over t'
    for i, ti in enumerate(t):
        a = ti * b[None, :K] + t[:, None] * b[None, l:l + K]          # (t', k)
        lp = 0.5 * np.sum(np.log1p(2 * a), axis=1) + pre
        s = np.sum(p[None, :K] * p[None, l:l + K] / (1 + 2 * a), axis=1)
        tot += np.sum(np.exp(0.5 * x[i] + 0.5 * x - lp) * s)
    return tot * h * h / np.pi


if __name__ == "__main__":
    r0 = R(0)
    print(f"grid {NG}: R(0) = E u^2 = {r0:.6f} (1-D quad 0.051102)")
    acc = r0
    l = 0
    vals = []
    while True:
        l += 1
        rl = R(l)
        vals.append(rl)
        acc += 2 * rl
        if l in (1, 2, 5, 10, 20, 40, 80) or (l > 40 and abs(rl) < 1e-7 * acc) or l >= 260:
            print(f"l={l}: R={rl:.6e} partial c2={acc:.6f}", flush=True)
        if (l > 40 and abs(rl) < 1e-7 * acc) or l >= 260:
            break
    tail = vals[-1] * (B2 / (1 - B2)) * 2
    print(f"c2 = {acc:.6f} (+ geometric tail estimate {tail:.2e}); c = 0.985347; c2/c^2 = {acc/0.985347**2:.5f}")
