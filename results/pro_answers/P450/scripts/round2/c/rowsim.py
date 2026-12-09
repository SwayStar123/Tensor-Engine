# Row form of sim.py, exact in law at finite n: given frozen x, (h0_i, v0_i) are iid and every update of W is
# (row scalar) x sign(x)^T (B = 1, eps = 0), so h_m = h0 - t c_n sum_l Q_l(row) with c_n = mean|x|.
# Statistic: mean_i (h_i(theta_k) - h_i(theta_0)).  Several steps, sign / Lion / Adam.
import sys
import numpy as np
from math import sqrt, pi
from sim import ACT


def run(n, name, kind, t, seed, beta=(0.9, 0.999), steps=2, y=1.0, b=1.0):
    rng = np.random.default_rng(seed)
    psi, dpsi = ACT[name]
    x = rng.standard_normal(n)
    cn = np.mean(np.abs(x))
    h0 = rng.standard_normal(n) * sqrt(np.mean(x * x))
    h, v = h0.copy(), rng.standard_normal(n)
    hist, mom = [], np.zeros(n)
    for step in range(1, steps + 1):
        chi = v @ psi(h) / n - y
        A = chi * v * dpsi(h)          # W-gradient row factor (times x_j / n)
        gv = chi * psi(h)               # v-gradient (times 1/n)
        hist.append(A)
        if kind == "sign":
            Q, Qv = np.sign(A), np.sign(gv)
        elif kind == "lion":
            b1, b2 = beta
            Q = np.sign(b1 * mom + (1 - b1) * A)
            mom = b2 * mom + (1 - b2) * A
            Qv = np.sign(gv) if step == 1 else np.sign(b1 * momv + (1 - b1) * gv)
            momv = (1 - b2) * gv if step == 1 else b2 * momv + (1 - b2) * gv
        else:
            b1, b2 = beta
            a = np.array([(1 - b1) * b1 ** (step - l) for l in range(1, step + 1)]) / (1 - b1 ** step)
            w = np.array([(1 - b2) * b2 ** (step - l) for l in range(1, step + 1)]) / (1 - b2 ** step)
            H = np.array(hist)
            den = np.sqrt(w @ (H * H))
            Q = np.where(den > 0, (a @ H) / np.where(den > 0, den, 1), 0.0)
            if step == 1:
                histv = []
            histv.append(gv)
            Hv = np.array(histv)
            denv = np.sqrt(w @ (Hv * Hv))
            Qv = np.where(denv > 0, (a @ Hv) / np.where(denv > 0, denv, 1), 0.0)
        h = h - t * cn * Q
        v = v - t * b * Qv
    return np.mean(h - h0)


if __name__ == "__main__":
    name, kind, t = sys.argv[1], sys.argv[2], float(sys.argv[3])
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    for n, seeds in ((4000, 400), (40000, 200), (400000, 50), (4000000, 12)):
        vals = [run(n, name, kind, t, s, steps=steps) for s in range(seeds)]
        print(f"{name} {kind} t={t} steps={steps} n={n}: {np.mean(vals):.5f} +- {np.std(vals) / sqrt(seeds):.5f}",
              flush=True)
