"""F200-G28: numpy Monte Carlo of the first-step response kernels in REPORT.md. Run: python fleet/G28/check_kernels.py

Model: K uses, G = D X^T (m x n), rows of D ~ N(0, Gamma) (signals), rows of X ~ N(0, S) (inputs, n x K); the output
change of use q is dH[:, q] = T(G) x_q; the kernel is E dH^T dH / m (per output coordinate). Each transform is executed
literally (its update rule at t = 1 from zero state), not through the formula it is compared with."""
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_ns = (ROOT / "tensor_engine" / "newton_schulz.py").read_text()
NS = tuple(float(v) for v in re.search(r"^NEWTON_SCHULZ = \(([^)]*)\)", _ns, re.M).group(1).split(","))
NS_STEPS = int(re.search(r"^NEWTON_SCHULZ_STEPS = (\d+)", _ns, re.M).group(1))

K = 3
S = np.array([[1.0, 0.5, 0.2], [0.5, 1.5, -0.3], [0.2, -0.3, 0.8]])
GAMMA = np.array([[1.2, -0.4, 0.3], [-0.4, 0.7, 0.25], [0.3, 0.25, 1.0]])
RESULTS = []


def root(a, p=0.5):
    w, v = np.linalg.eigh(a)
    return (v * np.clip(w, 0, None) ** p) @ v.T


def draw(rng, m, n, s=S, gamma=GAMMA):
    k = len(s)
    return rng.standard_normal((m, k)) @ root(gamma), rng.standard_normal((n, k)) @ root(s)


# ----- quadratures (trapezoid in log t: the integrands are analytic and decay at both ends) -----
_Y = np.linspace(-40.0, 40.0, 8001)


def ratio_moment(s, gamma):
    """Q' = E_{d ~ N(0, Gamma)} d d^T / (d^T S d) = Int_0^inf det(I + 2 t Gamma S)^-1/2 Gamma (I + 2 t S Gamma)^-1 dt."""
    eye, out = np.eye(len(s)), 0.0
    for y in _Y:
        t = math.exp(y)
        out = out + t * np.linalg.det(eye + 2 * t * gamma @ s) ** -0.5 * gamma @ np.linalg.inv(eye + 2 * t * s @ gamma)
    return out * (_Y[1] - _Y[0])


def root_moment(s, gamma):
    """B = E_{x ~ N(0, S)} x x^T / sqrt(x^T Gamma x) = 2/sqrt(pi) Int_0^inf det(I + 2 u^2 S Gamma)^-1/2 S (I + 2 u^2 Gamma S)^-1 du."""
    eye, out = np.eye(len(s)), 0.0
    for y in _Y:
        u = math.exp(y)
        out = out + u * np.linalg.det(eye + 2 * u * u * s @ gamma) ** -0.5 * s @ np.linalg.inv(eye + 2 * u * u * gamma @ s)
    return out * (_Y[1] - _Y[0]) * 2 / math.sqrt(math.pi)


# ----- executed first steps (t = 1, zero state) -----
EPS = 1e-12


def adam(g, b1=0.9, b2=0.999):
    m, v = (1 - b1) * g, (1 - b2) * g * g
    return (m / (1 - b1)) / (np.sqrt(v / (1 - b2)) + EPS)


def lion(g, b1=0.9):
    return np.sign((1 - b1) * g)


def adamax(g, b1=0.9, b2=0.999):
    return ((1 - b1) * g / (1 - b1)) / np.maximum(b2 * 0.0, np.abs(g) + EPS)


def rmsprop(g, alpha=0.99):
    return g / (np.sqrt((1 - alpha) * g * g) + EPS)


def adafactor(g, b2=0.999):
    r, c = (1 - b2) * (g * g).sum(1) / (1 - b2), (1 - b2) * (g * g).sum(0) / (1 - b2)
    return g / np.sqrt(np.outer(r, c) / r.sum())


def row_blocks(g):
    return g / np.sqrt((g * g).mean(1, keepdims=True))


def column_blocks(g):
    return g / np.sqrt((g * g).mean(0, keepdims=True))


def polar(g):
    u, _, vt = np.linalg.svd(g, full_matrices=False)
    r = len(S)
    return u[:, :r] @ vt[:r]


def quintic(g):
    a, b, c = NS
    x = g / np.linalg.norm(g)
    tall = x.shape[0] > x.shape[1]
    x = x.T if tall else x
    for _ in range(NS_STEPS):
        s = x @ x.T
        x = a * x + (b * s + c * s @ s) @ x
    return x.T if tall else x


def quintic_map(s):
    a, b, c = NS
    for _ in range(NS_STEPS):
        s = a * s + b * s ** 3 + c * s ** 5
    return s


def kronecker(g, e):
    def inverse_root(stat):
        w, v = np.linalg.eigh(stat)
        return (v * (w + 1e-13 * w.max()) ** -e) @ v.T      # a damping far below the K occupied eigenvalues
    return inverse_root(g @ g.T) @ g @ inverse_root(g.T @ g)


def soap(g):
    ql, qr = np.linalg.eigh(g @ g.T)[1], np.linalg.eigh(g.T @ g)[1]
    rot = ql.T @ g @ qr
    return ql @ (rot / (np.abs(rot) + 1e-7 * np.abs(rot).max())) @ qr.T     # the damping sits above roundoff


def trust(inner, g, w):
    q = inner(g)
    return np.linalg.norm(w) * q / np.linalg.norm(q)


# ----- harness -----
def record(name, source, got, want, tol):
    """``tol`` None: an approximation whose error is reported, not gated."""
    scale = np.sqrt(np.outer(np.diag(want), np.diag(want)))
    err = float(np.max(np.abs(got - want) / scale))
    RESULTS.append((name, source, err, tol, tol is None or err < tol))


def given_inputs(step, x, m, seed, gamma=GAMMA):
    """E dH^T dH / m at fixed inputs ``x``, over ``m`` signal rows."""
    d = np.random.default_rng(seed).standard_normal((m, len(gamma))) @ root(gamma)
    dh = step(d @ x.T) @ x
    return dh.T @ dh / m


def mc_kernel(step, m, n, reps, seed, s=S, gamma=GAMMA):
    """E dH^T dH / m over ``reps`` draws of (D, X)."""
    rng, out = np.random.default_rng(seed), 0.0
    for _ in range(reps):
        d, x = draw(rng, m, n, s, gamma)
        dh = step(d @ x.T) @ x
        out = out + dh.T @ dh / m
    return out / reps


def wishart_sandwich(n, s, gamma):
    """E Sn Gamma Sn for Sn = X^T X, X of n rows N(0, S)."""
    return n * (n + 1) * s @ gamma @ s + n * np.trace(gamma @ s) * s


def sign_kernel(n, s, gamma):
    """Exact at every n: n^2 (2/pi) Q + n (S - (2/pi) Q), Q = S Q' S."""
    q = s @ ratio_moment(s, gamma) @ s
    return 2 / math.pi * n * (n - 1) * q + n * s


def main():
    # 1 linear (SGD) and its momentum forms: h0^2 E Sn Gamma Sn
    m, n = 64, 48
    lin = wishart_sandwich(n, S, GAMMA)
    record("SGD", "closed form", mc_kernel(lambda g: g, m, n, 4000, 1), lin, 0.02)
    mu = 0.9
    for name, h0 in (("heavy ball", 1.0), ("EMA momentum", 1 - mu), ("Nesterov", 1 + mu), ("Nesterov EMA", 1 - mu * mu)):
        def step(g, name=name):
            state = (1 - mu if "EMA" in name else 1.0) * g        # M_1 from M_0 = 0
            if name == "Nesterov":
                return g + mu * state
            return mu * state + (1 - mu) * g if name == "Nesterov EMA" else state
        record(name, "closed form", mc_kernel(step, m, n, 4000, 1), h0 * h0 * lin, 0.02)

    # 2 entrywise sign family
    m, n = 64, 96
    sign = sign_kernel(n, S, GAMMA)
    record("Adam (first step)", "1-D quadrature", mc_kernel(adam, m, n, 3000, 2), sign, 0.02)
    record("sign / Lion", "1-D quadrature", mc_kernel(lion, m, n, 3000, 2), sign, 0.02)
    record("Adamax", "1-D quadrature", mc_kernel(adamax, m, n, 3000, 2), sign, 0.02)
    record("RMSprop (alpha 0.99)", "1-D quadrature", mc_kernel(rmsprop, m, n, 3000, 2), sign / (1 - 0.99), 0.02)
    one_s, one_g = np.array([[1.7]]), np.array([[0.6]])
    k1 = np.array([[2 / math.pi * n * (n - 1) * 1.7 + n * 1.7]])
    record("sign, one use (K = 1)", "closed form", mc_kernel(lion, m, n, 3000, 3, one_s, one_g), k1, 0.02)
    record("quadrature Q' at K = 1 = 1/S", "closed form", ratio_moment(one_s, one_g), 1 / one_s, 1e-6)
    # large-K_eff closure (2/pi) S Gamma S / tr(S Gamma): equicorrelated, 24 uses
    big = 24
    sb, gb = 0.7 * np.eye(big) + 0.3, 0.9 * np.eye(big) + 0.1
    closure = sb @ gb @ sb / np.trace(sb @ gb)
    record("ratio closure of Q, 24 uses, rho 0.3", "approximation, reported", sb @ ratio_moment(sb, gb) @ sb, closure,
           None)
    sw = 0.98 * np.eye(big) + 0.02
    record("ratio closure of Q, 24 uses, rho 0.02", "approximation, reported", sw @ ratio_moment(sw, gb) @ sw,
           sw @ gb @ sw / np.trace(sw @ gb), None)

    # 3 normalisers at large m, n (leading order in n; O(1/n), O(1/m) corrections)
    m = n = 768
    qp, b = ratio_moment(S, GAMMA), root_moment(S, GAMMA)
    x = draw(np.random.default_rng(4), 1, 64)[1]
    sn = x.T @ x
    record("row blocks (Adam-mini rows), given X", "1-D quadrature (exact in n)",
           given_inputs(row_blocks, x, 200000, 4), 64 * sn @ ratio_moment(sn, GAMMA) @ sn, 0.01)
    record("column blocks", "1-D quadrature, m, n -> inf", mc_kernel(column_blocks, m, n, 40, 4),
           n * n * b @ GAMMA @ b, 0.02)
    record("Adafactor", "two 1-D quadratures, m, n -> inf", mc_kernel(adafactor, m, n, 40, 4),
           n * n * np.trace(S @ GAMMA) * b @ qp @ b, 0.02)
    rng = np.random.default_rng(5)
    d1, x1 = draw(rng, 40, 56, one_s, one_g)
    assert np.allclose(adafactor(d1 @ x1.T), np.sign(d1 @ x1.T), atol=1e-9), "Adafactor on a rank-one gradient is its sign"

    # 4 spectral family: exact identities at fixed (D, X), then the population limit
    rng = np.random.default_rng(6)
    m, n = 40, 56
    d, x = draw(rng, m, n)
    g, a, sn = d @ x.T, d.T @ d, x.T @ x
    rs = root(sn)
    mm = rs @ a @ rs

    def spectral(f):
        w, v = np.linalg.eigh(mm)
        return rs @ (v * f(np.sqrt(w)) ** 2) @ v.T @ rs

    def total(step):
        dh = step(g) @ x
        return dh.T @ dh

    record("Muon polar", "closed form (identity)", total(polar), sn, 1e-9)
    mean = np.linalg.inv(root(a)) @ root(root(a) @ sn @ root(a)) @ np.linalg.inv(root(a))
    assert np.allclose(polar(g) @ x, d @ mean, atol=1e-9), "polar step's output change is D (A^-1 # Sn)"
    record("SOAP (two-sided)", "closed form (identity)", total(soap), sn, 1e-5)
    record("Muon quintic", "closed form (identity)", total(quintic),
           spectral(lambda sv: quintic_map(sv / math.sqrt(np.trace(mm)))), 1e-8)
    record("Shampoo (1/4, 1/4): power 0", "closed form (identity)", total(lambda t: kronecker(t, 0.25)), sn, 1e-6)
    record("Kronecker (1/8, 1/8): power 1/2", "closed form (identity)", total(lambda t: kronecker(t, 0.125)),
           spectral(np.sqrt), 1e-6)
    record("SGD as spectral power 1", "closed form (identity)", total(lambda t: t), spectral(lambda sv: sv), 1e-9)

    w0 = rng.standard_normal((m, n)) * 0.1
    record("LARS", "closed form (identity)", total(lambda t: trust(lambda q: q, t, w0)),
           np.sum(w0 * w0) * sn @ a @ sn / np.trace(a @ sn), 1e-9)
    m, n = 64, 96
    w0 = np.random.default_rng(7).standard_normal((m, n)) * 0.1
    record("LAMB", "1-D quadrature", mc_kernel(lambda t: trust(adam, t, w0), m, n, 3000, 2),
           np.sum(w0 * w0) / (m * n) * sign_kernel(n, S, GAMMA), 0.02)

    # population limit in the signals at fixed inputs: A -> m Gamma (m >> K)
    m, n = 4096, 128
    x = draw(np.random.default_rng(8), 1, n)[1]
    rs = root(x.T @ x)
    w, v = np.linalg.eigh(rs @ GAMMA @ rs)

    def population(f2):
        return rs @ (v * f2) @ v.T @ rs / m

    record("Muon quintic, m -> inf", "closed form", given_inputs(quintic, x, m, 8),
           population(quintic_map(np.sqrt(w / w.sum())) ** 2), 0.02)
    record("Kronecker (1/8, 1/8), m -> inf", "closed form", given_inputs(lambda t: kronecker(t, 0.125), x, m, 8),
           population(np.sqrt(m * w)), 0.02)

    # 5 Adam at stationarity: zero-mean gradients on fresh inputs each step, beta2 -> 1
    b1, b2, steps, m, n = 0.9, 0.999, 8000, 20000, 48
    rng = np.random.default_rng(9)
    mom, v2, past = np.zeros((m, n)), np.zeros((m, n)), np.zeros((n, n))
    for t in range(1, steps + 1):
        d, x = draw(rng, m, n)
        g = d @ x.T
        past = b1 * b1 * (past + (1 - b1) ** 2 * x @ GAMMA @ x.T)      # Sum_{k >= 1} h_k^2 X_k Gamma X_k^T, h_k = (1 - b1) b1^k
        mom = b1 * mom + (1 - b1) * g
        v2 = b2 * v2 + (1 - b2) * g * g
    past = (past - b1 * b1 * (1 - b1) ** 2 * x @ GAMMA @ x.T) / b1 ** 2      # the loop's last term is the current step's
    dh = ((mom / (1 - b1 ** steps)) / (np.sqrt(v2 / (1 - b2 ** steps)) + EPS)) @ x
    sn, tr = x.T @ x, np.trace(S @ GAMMA)
    # given the inputs of every step; over the past inputs E past = tail tr(S Gamma) I, tail = (1 - b1) b1^2 / (1 + b1)
    record("Adam, stationary (noise-dominated), given X", "closed form", dh.T @ dh / m,
           ((1 - b1) ** 2 * sn @ GAMMA @ sn + x.T @ past @ x) / tr, 0.03)
    tail = (1 - b1) * b1 * b1 / (1 + b1)
    record("Adam, stationary: E of the past term", "closed form", np.array([[np.trace(past) / (n * tr)]]),
           np.array([[tail]]), 0.1)

    width = max(len(r[0]) for r in RESULTS)
    for name, source, err, tol, ok in RESULTS:
        verdict = "INFO" if tol is None else "PASS" if ok else "FAIL"
        print(f"{verdict}  {name:<{width}}  {source:<32}  max rel err {err:.2e}" + ("" if tol is None else f"  (tol {tol:g})"))
    failed = [r[0] for r in RESULTS if not r[4]]
    print(f"{len(RESULTS) - len(failed)} passed, {len(failed)} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
