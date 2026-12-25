"""F200-T06 check: fixed-beta stationary response of degree-0 transforms (numpy only).

Executes the transforms on synthetic gradients g_t = A u + s xi_t (xi iid N(0, I), s = sigma / sqrt(B)) behind a fixed
EMA and compares the stationary mean response J and integrated covariance Gamma with the derivation in REPORT.md.
Predictions are closed forms, quadrature over the input law, or the executed map's Jacobian: nothing is fitted.
Exit status 0 iff every positive check passes and every negative control fails the check it is planted against.
"""
import math
import sys

import numpy as np

NEWTON_SCHULZ = (3.4445, -4.7750, 2.0315)   # tensor_engine/newton_schulz.py:33
NEWTON_SCHULZ_STEPS = 5
NEWTON_SCHULZ_EPS = 1e-7
BETA1, BETA2 = 0.5, 0.8
S1_OVER_ROOT_S2 = math.sqrt((1 + BETA1) / (1 - BETA1))     # EMA: S1 = 1, S2 = (1 - b) / (1 + b)
PHIS = (0.025, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 128.0, 512.0)
PAIRS, BURN, LENGTH = 3000, 60, 256
# tolerances, fixed before the first run
TOL_EXPONENT, TOL_SLOPE, TOL_SATURATED, TOL_CLOSED, TOL_FLAT = 0.05, 0.04, 0.06, 0.02, 0.08


def quintic(m):
    """`newton_schulz.orthogonalise` on a batch of wide matrices."""
    a, b, c = NEWTON_SCHULZ
    x = m / (np.linalg.norm(m, axis=(-2, -1), keepdims=True) + NEWTON_SCHULZ_EPS)
    for _ in range(NEWTON_SCHULZ_STEPS):
        s = x @ np.swapaxes(x, -1, -2)
        x = a * x + (b * s + c * s @ s) @ x
    return x


def polar(m):
    u, _, vt = np.linalg.svd(m, full_matrices=False)
    return u @ vt


def l2_lmo(m):
    return m / np.linalg.norm(m.reshape(len(m), -1), axis=1).reshape((-1,) + (1,) * (m.ndim - 1))


class Readout:
    """A step T(m), m the EMA of the gradients; ``second`` adds Adam's EMA of squares with ``eps`` added to its root."""

    def __init__(self, name, shape, post, entrywise, second=False, eps=0.0, degree=0):
        self.name, self.shape, self.post, self.entrywise = name, shape, post, entrywise
        self.second, self.eps, self.degree = second, eps, degree

    def static(self, m):
        """The constant-history readout T-bar (bias-corrected filters hold their input)."""
        return m / (np.abs(m) + self.eps) if self.second else self.post(m)

    def chain(self, mean, s, noise):
        m = np.zeros_like(noise[0])
        v = np.zeros_like(m)
        total = np.zeros_like(m)
        for t, xi in enumerate(noise):
            g = mean + s * xi
            m = BETA1 * m + (1 - BETA1) * g
            if self.second:
                v = BETA2 * v + (1 - BETA2) * g * g
            if t >= BURN:
                total += m / (np.sqrt(v) + self.eps) if self.second else self.post(m)
        return total


def measure(readout, u, a, s, seed):
    """(J, Gamma_total) at mean a u and noise sd s, on antithetic pairs of chains."""
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal((BURN + LENGTH, PAIRS) + readout.shape)
    sums = readout.chain(a * u, s, np.concatenate([xi, -xi], axis=1))
    j = sums.mean(axis=0) / LENGTH
    gamma = ((sums - sums.mean(axis=0)) ** 2).mean(axis=0).sum() / LENGTH
    return j, gamma


def jacobian(readout, u):
    """The executed static map's Jacobian at u (central differences)."""
    h, flat = 1e-6, u.reshape(-1)
    cols = []
    for i in range(flat.size):
        e = np.zeros_like(flat)
        e[i] = h
        up = readout.static((flat + e).reshape((1,) + u.shape))
        down = readout.static((flat - e).reshape((1,) + u.shape))
        cols.append(((up - down) / (2 * h)).reshape(-1))
    return np.stack(cols, axis=1)


def alignment(readout, rng):
    """c = E <T(Z), Z> / n over the input law (quadrature by sampling the static map, no chain)."""
    z = rng.standard_normal((200_000,) + readout.shape)
    return float((readout.static(z) * z).sum() / z.size)


def local_exponents(js):
    """lr batch exponent 1 - dlog J / dlog B between neighbouring batches (phi ~ sqrt B), from lr ~ B / J."""
    logs = np.log(np.array(PHIS))
    return 1 - 0.5 * np.diff(np.log(js)) / np.diff(logs)


def report(readout, u, seed, closed_c=None):
    unit = u / np.linalg.norm(u)
    # a batch sweep at fixed mean and token noise: phi = A sqrt(B) / sigma moves through s = sigma / sqrt(B) alone
    rows = [measure(readout, u, 1.0, 1 / phi, seed) for phi in PHIS]
    js = np.array([float((j * unit).sum()) for j, _ in rows])
    gammas = np.array([g for _, g in rows])
    transverse = max(float(np.linalg.norm(j - (j * unit).sum() * unit)) / abs(float((j * unit).sum()))
                     for j, _ in rows[:3])
    checks = {}
    ok = bool((js > 0).all())
    exps = local_exponents(js) if ok else np.full(len(PHIS) - 1, np.nan)
    checks["exponent 1/2 noise-dominated"] = ok and abs(exps[0] - 0.5) < TOL_EXPONENT
    checks["exponent 1 signal-dominated"] = ok and abs(exps[-1] - 1.0) < TOL_EXPONENT
    # degree 0: J depends on (A, s) through A / s alone (same seed, both scaled by 7)
    j_scaled, g_scaled = measure(readout, u, 7.0, 7 / PHIS[5], seed)
    checks["SNR collapse"] = bool(np.allclose(j_scaled, rows[5][0], rtol=1e-6, atol=1e-9)
                                  and math.isclose(g_scaled, rows[5][1], rel_tol=1e-6))
    q = np.array(PHIS) ** 2 * gammas / js ** 2 if ok else np.full(len(PHIS), np.nan)
    checks["diffusion batch-free, noise-dominated"] = ok and abs(q[1] / q[0] - 1) < TOL_FLAT
    line = {"exps": exps, "js": js, "gammas": gammas, "transverse": transverse}
    if readout.second and not readout.eps:
        # Euler: the saturated linear filter h - h2 has zero DC gain, so phi^2 Gamma is the window's boundary term only
        tails = sum((BETA1 ** j - BETA2 ** j) ** 2 for j in range(1, 400))
        boundary = 2 * u.size * tails / LENGTH
        checks["phi^2 Gamma = window boundary term (zero DC gain)"] = abs(
            PHIS[-1] ** 2 * gammas[-1] / boundary - 1) < TOL_SATURATED
    if readout.second or readout.degree:
        return checks, line
    c = alignment(readout, np.random.default_rng(seed + 1))
    if closed_c is not None:
        checks["alignment closed form"] = abs(c / closed_c - 1) < TOL_CLOSED
    slope = S1_OVER_ROOT_S2 * c * np.linalg.norm(u)
    checks["susceptibility = (S1/sqrt S2) c"] = abs(js[0] / (PHIS[0] * slope) - 1) < TOL_SLOPE
    checks["mean response parallel to u"] = transverse < TOL_SLOPE
    static = readout.static(u[None])[0]
    d = jacobian(readout, u)
    checks["Euler: DT(u) u = 0"] = float(np.linalg.norm(d @ u.reshape(-1))) < 1e-4
    plateau = float((static * unit).sum())
    checks["plateau T(u)"] = abs(js[-1] / plateau - 1) < TOL_CLOSED
    saturated = float((d ** 2).sum())
    if readout.entrywise:
        checks["phi^2 Gamma -> 0 (entrywise)"] = PHIS[-1] ** 2 * gammas[-1] < 0.02
    else:
        checks["phi^2 Gamma -> |DT(u)|_F^2"] = abs(PHIS[-1] ** 2 * gammas[-1] / saturated - 1) < TOL_SATURATED
        checks["diffusion batch-free, signal-dominated"] = abs(q[-1] / q[-2] - 1) < TOL_FLAT
    cross = plateau / slope
    mids = np.sqrt(np.array(PHIS[:-1]) * np.array(PHIS[1:]))
    at = float(np.exp(np.interp(0.75, exps, np.log(mids))))
    checks["crossover within 4x of T(u)/chi"] = cross / 4 < at < 4 * cross
    line.update(c=c, cross=cross, at=at, saturated=saturated)
    return checks, line


def sign_closed_forms(line):
    """Sign of an EMA: J = erf(theta / sqrt 2) across the crossover, Gamma(0) by the arcsine law."""
    theta = np.array(PHIS) * S1_OVER_ROOT_S2
    exact = np.array([2 * math.erf(t / math.sqrt(2)) for t in theta])      # |u| = 2
    arcsine = 4 * (1 + 2 * sum(2 / math.pi * math.asin(BETA1 ** j) for j in range(1, 200)))  # 4 entries
    return {"J = erf(theta/sqrt 2) on the whole grid": bool(np.max(np.abs(line["js"] / exact - 1)) < TOL_CLOSED),
            "Gamma(0) = arcsine sum": abs(line["gammas"][0] / arcsine - 1) < TOL_SATURATED}


def rademacher_sign():
    """Negative control for the Gaussian premise: sign without momentum under +-1 noise has J = 0 for phi < 1."""
    rng = np.random.default_rng(5)
    xi = rng.choice((-1.0, 1.0), size=400_000)
    js = np.array([np.sign(phi + xi).mean() for phi in PHIS[:2]])
    return bool((js > 0).all() and abs(local_exponents(np.append(js, np.ones(len(PHIS) - 2)))[0] - 0.5) < TOL_EXPONENT)


def main():
    rng = np.random.default_rng(0)
    vec = np.ones(4)
    mat = rng.standard_normal((3, 4))
    mat *= math.sqrt(mat.size) / np.linalg.norm(mat)
    c_l2 = math.sqrt(2) * math.gamma(2.5) / math.gamma(2.0) / 4
    positive = [
        (Readout("sign (l-inf LMO)", (4,), np.sign, True), vec, math.sqrt(2 / math.pi)),
        (Readout("l2 LMO (dual)", (4,), l2_lmo, False), vec, c_l2),
        (Readout("exact polar (spectral LMO)", (3, 4), polar, False), mat, None),
        (Readout("Muon quintic (executed)", (3, 4), quintic, False), mat, None),
        (Readout("Adam normaliser, eps = 0", (4,), None, True, second=True), vec, None),
    ]
    failed = []
    for index, (readout, u, closed) in enumerate(positive):
        checks, line = report(readout, u, 100 + index, closed)
        if index == 0:
            checks.update(sign_closed_forms(line))
        print(f"\n{readout.name}")
        print("  phi        " + " ".join(f"{p:8g}" for p in PHIS))
        print("  J.u        " + " ".join(f"{j:8.4f}" for j in line["js"]))
        print("  phi^2 Gam  " + " ".join(f"{p * p * g:8.4f}" for p, g in zip(PHIS, line["gammas"])))
        print("  lr exp         " + " ".join(f"{e:8.3f}" for e in line["exps"]))
        if "c" in line:
            print(f"  c = {line['c']:.4f}  crossover phi_x = {line['cross']:.3f} (exponent 3/4 at {line['at']:.3f})  "
                  f"|DT(u)|_F^2 = {line['saturated']:.4f}  transverse J = {line['transverse']:.4f}")
        for name, passed in checks.items():
            print(f"  {'PASS' if passed else 'FAIL'}  {name}")
            if not passed:
                failed.append(f"{readout.name}: {name}")
    print("\nnegative controls (each must FAIL its planted check)")
    controls = []
    heavy, _ = report(Readout("heavy ball (degree 1)", (4,), lambda m: m, False, degree=1), vec, 200)
    controls.append(("degree-1 step: exponent 1/2 noise-dominated", heavy["exponent 1/2 noise-dominated"]))
    controls.append(("degree-1 step: SNR collapse", heavy["SNR collapse"]))
    fixed, _ = report(Readout("Adam, fixed eps", (4,), None, True, second=True, eps=1.0), vec, 201)
    controls.append(("Adam with eps fixed (not co-scaled): SNR collapse", fixed["SNR collapse"]))
    controls.append(("sign under Rademacher noise: exponent 1/2", rademacher_sign()))
    for name, passed in controls:
        print(f"  {'UNEXPECTED PASS' if passed else 'fails as planted'}  {name}")
        if passed:
            failed.append(f"negative control passed: {name}")
    print(f"\n{'OK' if not failed else 'FAILED: ' + '; '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
