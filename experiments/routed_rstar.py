"""The routed product's limiting correlation ratio r* (D = P = F = 1, V = 2, kappa = 1), numerically (CPU, numpy;
equation numbers are the paper derivation's).

    python -m experiments.routed_rstar mc 400000          # Monte Carlo of r*'s quadrature: A, B, r* (outer x, two inner
    draws)
    python -m experiments.routed_rstar approach 512,2048,8192,32768 100000   # rho_0(k) - r*, j terms only sampled
    python -m experiments.routed_rstar bound              # the error bound at k = 32 ... 1e9

(54)-(55): per expert Q = O + j C, j = sign(1 + sum d). Off the diagonal E Q_1 Q_2 = A + 2 E j O_1 C_2 and on it
E Q^2 = B + 2 E j O C, so with A, B from `tests/test_routed_product_rho._r_star`'s quadrature only the j terms are
sampled; they vanish as k grows."""
import argparse
import math

import numpy as np
from scipy.special import expit
from scipy.stats import norm

A, B = 0.0955775, 4.4501671           # `_r_star`'s numerator and denominator (step 1e-3, radius 9)
assert abs(A / B - 0.0214773) < 1e-6        # the test's pin on `_r_star`


def terms(x, r, g, u, b):
    """(O, C, d) of (54)-(55) for stream x and expert draws r, g, u, b (broadcast)."""
    gx = g * x
    gate = expit(gx)
    psi, dpsi = gx * gate, gate * (1 + gx * (1 - gate))
    v, q = b * u * x * psi, b * u * (psi + gx * dpsi)
    size = np.abs(x * psi) * (np.abs(u) + np.abs(b)) + np.abs(b * u) * x * x * np.abs(dpsi)
    phi = np.sqrt(np.logaddexp(0, r * x))
    dphi = expit(r * x) / (2 * phi)
    return (dphi * (np.abs(x) * np.sign(v) * size + r * q), dphi * (r * size + np.abs(x) * np.sign(v) * q),
            dphi * r * v + phi * q)


def monte_carlo(n, seed=0, chunk=2000, inner=2000):
    """A (two independent inner means per x: unbiased for E(C|x)^2), B and r* with its delta-method error."""
    rng = np.random.default_rng(seed)
    numerator, denominator = [], []
    for _ in range(n // chunk):
        O, C, _ = terms(rng.standard_normal((chunk, 1)), *(rng.standard_normal((chunk, 2 * inner)) for _ in range(4)))
        numerator.append(C[:, :inner].mean(1) * C[:, inner:].mean(1))
        denominator.append((O * O + C * C).mean(1))
    numerator, denominator = np.concatenate(numerator), np.concatenate(denominator)
    ratio = numerator.mean() / denominator.mean()
    return numerator.mean(), denominator.mean(), ratio, (numerator - ratio * denominator).std() / math.sqrt(
        len(numerator)) / denominator.mean()


def approach(k, n, seed=0):
    """rho_0(k) - r* and sqrt(k) E j O_1 C_2, sqrt(k) E j O_1 C_1 with their standard errors."""
    rng = np.random.default_rng(seed)
    chunk, off, on = max(1, 8_000_000 // k), [], []
    for done in range(0, n, chunk):
        m = min(chunk, n - done)
        O, C, d = terms(rng.standard_normal((m, 1)), *(rng.standard_normal((m, k)) for _ in range(4)))
        j, both = np.sign(1 + d.sum(1)), (O * C).sum(1)
        off.append(j * (O.sum(1) * C.sum(1) - both) / (k * (k - 1)))
        on.append(j * both / k)
    off, on = np.concatenate(off), np.concatenate(on)
    rho = (A + 2 * off.mean()) / (B + 2 * on.mean())
    return (rho - A / B, *(math.sqrt(k) * value for value in (off.mean(), off.std() / math.sqrt(n), on.mean(),
                                                              on.std() / math.sqrt(n))))


def bound(ks, step=0.02, inner=200_000, seed=0):
    """delta_n(k), delta_d(k) and the bound on |rho_0(k) - r*| (inf where delta_d >= B); outer x by
    trapezoid, inner expectations by Monte Carlo."""
    p = (norm.cdf(2) - norm.cdf(1)) * (norm.cdf(1) - 0.5) * 2 * (1 - norm.cdf(1))
    h0 = math.sqrt(math.log(2))                  # (59)'s h_0, with p the good event's probability
    rng = np.random.default_rng(seed)
    grid = np.arange(-10, 10 + step / 2, step)
    grid = grid[np.abs(grid) > step / 4]
    n1 = n2 = d1 = d2 = 0.0
    for x, weight in zip(grid, norm.pdf(grid) * step):
        O, C, d = terms(x, *(rng.standard_normal(inner) for _ in range(4)))
        n1 += weight * np.abs(O * d).mean() * np.abs(C).mean() / abs(x)
        n2 += weight * np.abs(O).mean() * np.abs(C).mean()
        d1 += weight * np.abs(O * C * d).mean() / abs(x)
        d2 += weight * np.abs(O * C).mean()
    rows = []
    for k in ks:
        delta_n = 4 / (h0 * math.sqrt(math.pi * p * (k - 2))) * n1 + 2 * math.exp(-(k - 2) * p / 8) * n2
        delta_d = 4 / (h0 * math.sqrt(math.pi * p * (k - 1))) * d1 + 2 * math.exp(-(k - 1) * p / 8) * d2
        rows.append((k, delta_n, delta_d, (delta_n + A / B * delta_d) / (B - delta_d) if delta_d < B else math.inf))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("mc", "approach", "bound"))
    parser.add_argument("args", nargs="*", help="mc: N; approach: K,K,... N")
    args = parser.parse_args()
    if args.what == "mc":
        print("A, B, r*, error:", monte_carlo(int(args.args[0])))
    elif args.what == "approach":
        for k in map(int, args.args[0].split(",")):
            print(k, "rho - r*, sqrt(k) E jO1C2 +- , sqrt(k) E jOC +- :", approach(k, int(args.args[1])))
    else:
        for row in bound((32, 128, 512, 2048, 8192, 10 ** 5, 2 * 10 ** 5, 10 ** 6)):
            print("k=%d delta_n=%.4g delta_d=%.4g bound=%.4g" % row)


if __name__ == "__main__":
    main()
