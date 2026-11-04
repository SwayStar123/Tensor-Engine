"""Float oracle of the closed two-step law of formal/.../Instance/TwoStep.lean (every quantity by tensor
Gauss-Hermite quadrature on the integrals as defined), and a finite-width simulation of the executed network
(MlpDefs.lean netStepU/W/V, MlpTDefs.lean header: x -> <v, tanh(W tanh(U x)/sqrt n)>_n, x = (1, 0), mu-P SGD with
lr eta*n, loss (f - 1)^2/2).  `python -m tools.order_one_cert.two_step_reference [--simulate]`."""
import argparse
import math

import numpy as np


def grid(N, dim):
    """Probabilists' Gauss-Hermite nodes (broadcastable per axis) and the product weight of the standard Gaussian."""
    x, w = np.polynomial.hermite_e.hermegauss(N)
    w = w / math.sqrt(2 * math.pi)
    shape = lambda i: [-1 if j == i else 1 for j in range(dim)]
    xs = [x.reshape(shape(i)) for i in range(dim)]
    wt = np.ones([1] * dim)
    for i in range(dim):
        wt = wt * w.reshape(shape(i))
    return xs, wt


def E(f, wt):
    return float((f * wt).sum())


def d(x):
    return 1 - np.tanh(x) ** 2


def smoothed_tanh(a, b, L=40.0, deg=600):
    """E_Z tanh(a + b Z) (Z standard normal) by a Chebyshev interpolant of the exact 1-D integral on [-L, L]."""
    z = np.linspace(-12, 12, 961)
    w = np.exp(-z**2 / 2) / math.sqrt(2 * math.pi) * (z[1] - z[0])
    cheb = np.polynomial.Chebyshev.interpolate(lambda t: (np.tanh(t[:, None] + b * z) * w).sum(1), deg, [-L, L])
    return cheb(np.clip(a, -L, L))


def moments(s, N=48):
    """Every quantity of TwoStep.lean at displacement s (N nodes per axis; Z is integrated by the smoothed_tanh interpolant)."""
    m = {}
    (z,), w = grid(N, 1)
    m["q"] = q = E(np.tanh(z) ** 2, w)
    sq = math.sqrt(q)
    m["beta"] = beta = E(d(sq * z) ** 2, w)
    m["alpha"] = alpha = E(d(z) ** 2, w)
    m["chi"] = chi = E(np.tanh(sq * z) ** 2, w)
    m["K"] = chi + beta * (q + alpha)

    (U, Y), w = grid(N, 2)
    u = U + s * d(U) * math.sqrt(beta) * Y
    X = np.tanh(u)
    m["C"] = C = E(np.tanh(U) * X, w)
    m["Q"] = Q = E(X**2, w)
    m["D"] = D = E(d(U) * d(u), w)
    m["J"] = J = s * (C + D)
    m["sigmaSq"] = sig = Q - C**2 / q

    (x, e, V), w = grid(N, 3)
    Hx = sq * x
    Hp = C / q * Hx + math.sqrt(sig) * e + J * V * d(Hx)
    a1 = V + s * np.tanh(Hx)
    p1 = a1 * d(Hp)
    m["F"] = F = E(a1 * np.tanh(Hp), w)
    m["rho"] = rho = E(V * d(Hx) * p1, w)
    m["S11"] = S11 = E(p1**2, w)
    m["omega"] = om = S11 - rho**2 / beta
    m["tau"] = tau = E(Hx * p1, w)
    m["epsE"] = eps = E(e * p1, w)
    m["kappa1"] = k1 = eps / math.sqrt(sig)
    m["kappa0"] = k0_ = (tau - C * k1) / q
    m["disp2"] = al = s * (1 - F)

    (U, Y, Nn), w = grid(N, 3)
    u = U + s * d(U) * math.sqrt(beta) * Y
    B = math.sqrt(beta) * Y
    b1 = rho / beta * B + math.sqrt(om) * Nn + (k0_ + s * rho) * np.tanh(U) + k1 * np.tanh(u)
    h2 = np.tanh(u + al * d(u) * b1)
    m["k0"] = k0 = E(np.tanh(U) * h2, w)
    m["kh"] = kh = E(np.tanh(u) * h2, w)
    m["Q2"] = Q2 = E(h2**2, w)
    m["mB"] = mB = E(B * h2, w)
    m["mN"] = mN = E(Nn * h2, w)
    m["kperp"] = kp = kh - C / q * k0
    m["v2"] = v2 = Q2 - k0**2 / q - kp**2 / sig
    m["ell0"] = l0 = mB / beta + s * k0 - rho * mN / (beta * math.sqrt(om))
    m["ell1"] = l1 = mN / math.sqrt(om) + al * kh

    (x, e, V), w = grid(N, 3)
    Hx = sq * x
    Hp = C / q * Hx + math.sqrt(sig) * e + J * V * d(Hx)
    a1 = V + s * np.tanh(Hx)
    p1 = a1 * d(Hp)
    H2 = k0 / q * Hx + kp / math.sqrt(sig) * e + l0 * (V * d(Hx)) + l1 * p1
    m["f2"] = E((a1 + al * np.tanh(Hp)) * smoothed_tanh(H2, math.sqrt(v2)), w)
    return m


def simulate(n, eta, seed, T=2):
    """Outputs f_1..f_T after T SGD steps of the executed network (float32 weights, one input x = (1, 0))."""
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((n, n), dtype=np.float32)
    U = rng.standard_normal((n, 2))
    v = rng.standard_normal(n)
    x = np.array([1.0, 0.0])
    fs = []
    for _ in range(T + 1):
        h1 = U @ x
        x1 = np.tanh(h1)
        h2 = (W @ x1.astype(np.float32)).astype(np.float64) / math.sqrt(n)
        f = float(v @ np.tanh(h2)) / n
        fs.append(f)
        if len(fs) > T:
            break
        lp = f - 1.0
        delta2 = lp * v * d(h2)
        dx1 = (W.T @ delta2.astype(np.float32)).astype(np.float64) / math.sqrt(n)
        gU = np.outer(dx1 * d(h1), x) / n
        gV = lp / n * np.tanh(h2)
        U = U - eta * n * gU
        v = v - eta * n * gV
        W -= np.float32(eta * n / (n * math.sqrt(n))) * np.outer(delta2, x1).astype(np.float32)
    return fs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--nodes", type=int, default=128)
    ap.add_argument("--widths", type=int, nargs="+", default=[2000, 8000])
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--etas", type=float, nargs="+", default=[1.4, 1.75, 1.277, 1.0])
    a = ap.parse_args()
    for eta in a.etas:
        mo = moments(eta, a.nodes)
        print(f"s={eta}: " + " ".join(f"{k}={v:.6f}" for k, v in mo.items()))
        if a.simulate:
            for n in a.widths:
                r = np.array([simulate(n, eta, sd) for sd in range(a.seeds)])
                mean, se = r.mean(0), r.std(0, ddof=1) / math.sqrt(a.seeds)
                print(f"  n={n}: f1={mean[1]:.4f}+-{se[1]:.4f} (F={mo['F']:.4f})  "
                      f"f2={mean[2]:.4f}+-{se[2]:.4f} (f2={mo['f2']:.4f})")


if __name__ == "__main__":
    main()
