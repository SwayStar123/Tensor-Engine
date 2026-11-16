"""P115 §8: sign and damped-Adam steps of a particle mean. Exact laws where possible (sums of exponentials are Gamma)."""
import numpy as np
from scipy import integrate, special, stats

from common import check, control, mse, summary

rng = np.random.default_rng(8)
phi, Phi = stats.norm.pdf, stats.norm.cdf


def gaussian_sign_moments():
    print("\n== (70)-(73) Gaussian sign moments; (75) the K = 3 example")
    N = 4_000_000
    for rho in (-0.6, 0.0, 0.3, 0.9):
        z = rng.standard_normal(N)
        w = rho * z + np.sqrt(1 - rho**2) * rng.standard_normal(N)
        s = np.sign(z) * np.sign(w)
        for nm, val, pred in (("(70)", s, 2 / np.pi * np.arcsin(rho)),
                              ("(71)", z**2 * s, 2 / np.pi * (np.arcsin(rho) + rho * np.sqrt(1 - rho**2))),
                              ("(72)", z * w * s, 2 / np.pi * (np.sqrt(1 - rho**2) + rho * np.arcsin(rho)))):
            m, se = mse(val)
            check(f"{nm} rho={rho}", abs(m - pred) < 4 * se, f"{m:.5f} vs {pred:.5f}")
    for t in (-1.0, 0.0, 0.7):
        for k, pred in ((0, 2 * Phi(t) - 1), (1, 2 * phi(t)), (2, 2 * Phi(t) - 1 - 2 * t * phi(t))):
            val = integrate.quad(lambda z: z**k * np.sign(t + z) * phi(z), -np.inf, -t)[0] + integrate.quad(lambda z: z**k * phi(z), -t, np.inf)[0]
            check(f"(73) k={k} t={t}", abs(val - pred) < 1e-9, f"{val:.8f} vs {pred:.8f}")
    r = np.array([-2 / 3, 1 / 3, 1 / 3])
    H0 = np.eye(3) / 3 - 1 / 9
    d1, d2 = -r, np.array([0, 1, -1]) / np.sqrt(3)
    ok = all(abs(-r @ (d1 + u * d2) - 2 / 3) < 1e-15 and abs((d1 + u * d2) @ H0 @ (d1 + u * d2) - 2 / 9 * (1 + u**2)) < 1e-15 for u in (-1, 0, 1))
    check("(75) a = 2/3, b = 2/9 (1 + U^2)", ok, "")


def esign_gamma(V, mu):
    """E sign(mean of V iid (Exp(1) - 1 + mu)) exactly: the sum of V Exp(1) is Gamma(V)."""
    return 1 - 2 * special.gammainc(V, V * (1 - mu))


def edgeworth():
    print("\n== (78) Edgeworth sign expansion at a local margin mu = t sigma / sqrt(V), exact (Gamma), skewness 2")
    gam = 2.0
    for t in (0.0, 0.5, 1.0, 2.0):
        rows = []
        for V in (16, 64, 256, 1024, 4096):
            exact = esign_gamma(V, t / np.sqrt(V))
            pred = 2 * Phi(t) - 1 - gam / (3 * np.sqrt(V)) * (1 - t**2) * phi(t)
            rows.append((V, V * abs(exact - pred), np.sqrt(V) * abs(exact - (2 * Phi(t) - 1))))
        Vr = np.array([x[1] for x in rows])
        check(f"(78) V x residual bounded, t={t}", Vr.max() < 1.0 and Vr[-1] <= 1.5 * Vr[2] + 1e-3,
              "  ".join(f"V={V}: {x:.3g}" for V, x, _ in rows))
        if t in (0.0, 2.0):
            dr = np.array([x[2] for x in rows])
            control(f"drop the V^-1/2 term, t={t}", dr[-1] > 0.05, f"sqrt(V) x residual -> {dr[-1]:.3f}")
    check("sqrt(V) E sign at t = 0 -> -gamma phi(0)/3", abs(np.sqrt(4096) * esign_gamma(4096, 0) + gam * phi(0) / 3) < 0.01,
          f"{np.sqrt(4096) * esign_gamma(4096, 0):.4f} vs {-gam * phi(0) / 3:.4f}")


def nonuniform():
    print("\n== §8.4 (79)-(80) at a FIXED small margin: the V^-1/2 coefficient moves with V; (77) is the uniform bound")
    gam, mu = 2.0, 0.05
    s2 = lambda V, mu=mu: (np.sqrt(2) * esign_gamma(2 * V, mu) - esign_gamma(V, mu)) / (np.sqrt(2) - 1)
    rows = [(V, esign_gamma(V, mu), s2(V)) for V in (16, 64, 256, 1024, 4096)]
    print("   " + "  ".join(f"V={V}: E sign {e:.3f}, half-power extrap {x:.3f}" for V, e, x in rows))
    grow = [V * abs(x - 1) for V, _, x in rows[:4]]
    check("at fixed mu, V x |extrapolation error| grows (no O(1/V) remainder: non-uniform in the margin)",
          all(b > a for a, b in zip(grow, grow[1:])), str([f"{g:.3g}" for g in grow]))
    check("half-power extrapolate leaves [-1, 1] (V = 256)", rows[2][2] > 1, f"{rows[2][2]:.3f}")
    at0 = [(V, V * abs(s2(V, 0.0))) for V in (16, 64, 256, 1024)]
    check("(80) at mu = 0 exactly: V x extrapolation error bounded", max(x for _, x in at0) < 1.0, str([f"{x:.3g}" for _, x in at0]))
    # (77): Y = mu + U(-1, 1), mu ~ U(-1/2, 1/2): P(0 < |mu| <= t) <= 2 t (C = 2, alpha = 1), w = 2
    for V in (16, 64, 256):
        N = 400_000
        m = rng.uniform(-0.5, 0.5, N)
        ybar = m + (rng.uniform(-1, 1, (N, V))).mean(1) if V <= 64 else m + rng.standard_normal(N) * np.sqrt(1 / (3 * V))
        val, se = mse(np.abs(np.sign(ybar) - np.sign(m)))
        bound = 2 * 2 * special.gamma(1.5) * (4 / (2 * V)) ** 0.5
        if V <= 64:
            check(f"(77) V={V}", val <= bound, f"{val:.4f} <= {bound:.4f}")
    # (76): fixed margin, bounded Y
    for V, mu in ((16, 0.2), (64, 0.1)):
        N = 400_000
        yb = mu + rng.uniform(-1, 1, (N, V)).mean(1)
        val = np.abs(np.sign(yb) - 1).mean()
        check(f"(76) V={V} mu={mu}", val <= 2 * np.exp(-2 * V * mu**2 / 4), f"{val:.4f} <= {2*np.exp(-2*V*mu**2/4):.4f}")
    # (79): a gain linear in E sign and a curvature in E sign^2 = 1: kappa_V has a V^-1/2 term that does not cancel
    V = np.array([256, 1024, 4096])
    a = np.array([esign_gamma(v, 0.0) for v in V]) + 1.0               # gain shifted to stay positive
    kap = 1 / a
    coef = (kap - 1) * np.sqrt(V)
    check("(79) kappa_V - kappa ~ (b_1/2 - kappa a_1/2)/(A sqrt V), no cancellation", np.allclose(coef, gam * phi(0) / 3, rtol=0.03),
          f"sqrt(V)(kappa_V - kappa) = {np.round(coef, 4)} vs {gam*phi(0)/3:.4f}")


def damped():
    print("\n== (81)-(83) damped Adam psi = x/(|x| + eps)")
    eps, sig = 0.5, 1.0
    for V in (4, 16, 256, 1024):
        aV = sig / (eps * np.sqrt(V))
        val = integrate.quad(lambda z: (aV * z) ** 2 / (1 + aV * abs(z)) ** 2 * stats.norm.pdf(z), -np.inf, np.inf, epsabs=1e-13)[0]
        r = val - (aV**2 - 4 * np.sqrt(2 / np.pi) * aV**3)
        check(f"(83) 0 <= r_V <= 9 a^4, V={V}", -1e-12 <= r <= 9 * aV**4, f"r = {r:.3g}, 9a^4 = {9*aV**4:.3g}")
        if V >= 256:
            control(f"(83) without the a^3 term, V={V}", abs(val - aV**2) > 9 * aV**4, f"|val - a^2| = {abs(val-aV**2):.3g}")
    psi = lambda x: x / (np.abs(x) + eps)
    for V, mu in ((4, 0.1), (16, -0.3)):
        N = 2_000_000
        yb = mu + rng.uniform(-np.sqrt(3), np.sqrt(3), (N, V)).mean(1)       # variance 1
        b1, b2 = abs(psi(yb).mean() - psi(mu)), abs((psi(yb) ** 2).mean() - psi(mu) ** 2)
        check(f"(81)-(82) V={V}", b1 <= 1 / (eps**2 * V) and b2 <= 1 / (eps**2 * V), f"{b1:.4f}, {b2:.4f} <= {1/(eps**2*V):.4f}")


if __name__ == "__main__":
    gaussian_sign_moments()
    edgeworth()
    nonuniform()
    damped()
    summary()
