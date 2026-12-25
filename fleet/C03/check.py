"""Numerical referee checks for F200-C03 (numpy only): python fleet/C03/check.py"""
import numpy as np

DS = np.logspace(6, 12, 13)
LOG_TAU = np.linspace(-40, 12, 400001)


def optimum(risk, D):
    """Grid argmin of risk(tau, T = tau D) over tau; returns (tau*, R*)."""
    tau = np.exp(LOG_TAU)
    values = risk(tau, tau * D)
    i = int(np.argmin(values))
    return tau[i], values[i], i


def slope(ys):
    return np.polyfit(np.log(DS), np.log(ys), 1)[0]


def run(name, risk, predicted):
    found = [optimum(risk, D) for D in DS]
    tau = np.array([f[0] for f in found])
    best = np.array([f[1] for f in found])
    edge = any(f[2] in (0, len(LOG_TAU) - 1) for f in found)
    print(f"{name:58s} tau* slope {slope(tau):+.4f}  predicted {predicted}  "
          f"displacement sqrt(R* T*) slope {slope(np.sqrt(best * tau * DS)):+.4f}{'  [argmin on grid edge]' if edge else ''}")
    return slope(tau)


print("1. exact power laws F T^-pi + G tau T^sigma")
for pi, sigma in [(0.5, 0.0), (1.0, 0.0), (2.0, 0.0), (0.5, 0.5), (1.0, 1.0), (0.7, -0.3), (0.3, -0.3)]:
    rho = pi + sigma
    got = run(f"  pi={pi} sigma={sigma} rho={rho:.1f} shift={(1 - rho) / (2 * (1 + rho)):+.4f}",
              lambda t, T: 3.0 * T ** -pi + 0.2 * t * T ** sigma, f"{-rho / (1 + rho):+.4f}")
    assert abs(got + rho / (1 + rho)) < 2e-3

print("2. missing hypotheses")
run("  pi=0, sigma=0.5 (no minimiser: tau -> 0)", lambda t, T: 3.0 + 0.2 * t * T ** 0.5, "-0.3333 by formula")
run("  pi=1, sigma=-1.5 (no minimiser: tau -> inf)", lambda t, T: 3.0 / T + 0.2 * t * T ** -1.5, "+0.3333 by formula")
run("  f = T^-1 clip(|log T| - 1/2, 0, 1) (zero near T=1), sigma=0",
    lambda t, T: np.clip(np.abs(np.log(T)) - 0.5, 0, 1) / T + 0.2 * t, "-0.5000 by formula")

print("3. endpoints are reached only by non-power laws")
run("  f = 1/log(e+T), sigma=0 (rho -> 0)", lambda t, T: 1 / np.log(np.e + T) + 0.2 * t, "-> 0 (logs)")
run("  f = exp(-T), sigma=0 (rho -> inf)", lambda t, T: np.exp(-T) + 0.2 * t, "-> -1 (logs)")

print("4. two-sided bounds only (prefactors oscillate in [1, 3]): k = tau* D^(rho/(1+rho)) stays in the proved band")
for pi, sigma in [(1.0, 0.0), (0.5, 0.5), (2.0, 1.0)]:
    rho = pi + sigma
    k = np.array([optimum(lambda t, T: (2 + np.sin(np.log(T))) * T ** -pi
                          + t * (2 + np.cos(1.7 * np.log(T))) * T ** sigma, D)[0] for D in DS]) * DS ** (rho / (1 + rho))
    low, high = (1 / 6) ** (1 / pi), 6 ** (1 / (1 + sigma))
    print(f"  pi={pi} sigma={sigma}: k in [{k.min():.3f}, {k.max():.3f}], proved band [{low:.3f}, {high:.3f}]")
    assert low <= k.min() and k.max() <= high

print("5. fixed-spectrum OU: lambda_i = i^-a, lambda_i c_i = i^-b, q_i = i^-s (exact f, S)")
i = np.arange(1, 200001, dtype=float)
for a, b, s in [(1.0, 2.0, 2.0), (2.0, 2.0, 3.0), (1.0, 2.0, 0.5), (2.0, 3.0, 0.0)]:
    lam = i ** -a
    pi, sigma = (b - 1) / a, max(0.0, (1 - s) / a)
    rho = pi + sigma
    tau = np.exp(np.linspace(-25, 2, 541))
    opt, disp = [], []
    for D in np.logspace(4, 7, 7):
        decay = np.exp(-2 * np.outer(tau * D, lam))
        risk = decay @ i ** -b + tau * ((1 - decay) @ i ** -s) / 4
        k = int(np.argmin(risk))
        opt.append(tau[k])
        disp.append(np.sqrt(risk[k] * tau[k] * D))
    logD = np.log(np.logspace(4, 7, 7))
    print(f"  a={a} b={b} s={s}: pi={pi:.2f} sigma={sigma:.2f}  tau* slope {np.polyfit(logD, np.log(opt), 1)[0]:+.3f}"
          f"  predicted {-rho / (1 + rho):+.3f}  shift {(1 - rho) / (2 * (1 + rho)):+.3f}"
          f"  sqrt(R* T*) slope {np.polyfit(logD, np.log(disp), 1)[0]:+.3f}"
          f"  tau* sqrt(D) slope {np.polyfit(logD, np.log(opt), 1)[0] + 0.5:+.3f}")
