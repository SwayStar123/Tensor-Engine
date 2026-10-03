"""Polynomial averaging power r in the noisy quadratic (todo P1.9; the shared model of T6).

One model, used by this file (Part A: the optimal r) and `anytime_theory.py` (Part B: the decay exponent).

Model (SGD on a quadratic with gradient noise; a normalising optimizer in the noise regime is the same
model with a rescaled lr, so eta below is "the optimizer's step in units of its normaliser"):

    mode i:  lambda_i = i^-a                       (curvature, power law)
             x_i(0)^2 = i^-b                       (initial squared distance, power law)
             x_i(t+1) = (1 - eta_t lambda_i) x_i(t) + eta_t sigma_i xi_t,   sigma_i^2 = sigma^2 lambda_i^m
    loss     L = 1/2 sum_i lambda_i E x_i^2        (sum over i approximated by an integral on a log grid)

m = 1: gradient noise covariance proportional to the Hessian (SGD on a linear model with Gaussian data,
the Fisher regime); m = 0: isotropic noise. Both are run; the claims below say which they hold for.

The anytime schedule: eta_t = eta0 for t <= t0 (the warm phase: DoG's constant-ish level), then
eta0 (t / t0)^-alpha. Averaged iterate: a_t = a_{t-1} + c_t (x_t - a_{t-1}), c_t = (r + 1) / (t + r), the
shipped recursion (`EngineOptimizer._anytime_update`; weights ~ s^r).

The loss of x and of a is computed EXACTLY, with no sampling: (x, a) is a linear system driven by
independent noise, so its mean and second moments obey closed recursions per mode (`simulate`).
`monte_carlo` checks them by sampling.

Asymptotics (continuous time, t -> infinity, eta = e t^-alpha, S(t) = int eta = e t^(1-alpha) / (1 - alpha),
scale-free power-law spectrum, no warm phase; derived in the docstrings of `bias_coefficient` and
`noise_coefficient`):

    bias(avg)  = B_r(alpha) S^-nu,                    nu = (a + b - 1) / a
    noise(avg) = sigma^2 N_r(alpha) S^p / (2 a T),    p = 1/a + 1 - m
    =>  at fixed alpha the loss is T^-kappa f(r; e T^(1-alpha)): r_opt is a function of one scale-free ratio.

    python -m experiments.averaging_theory --seeds 0,1,2
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Spectrum:
    """Power-law modes on a grid: ``lam``, quadrature weight ``w`` (modes per grid point), x0^2, sigma_i^2."""
    a: float = 1.5
    b: float = 1.2
    m: float = 1.0
    sigma2: float = 1.0
    n_int: int = 40
    per_decade: int = 24
    i_max: float = 1e9

    def grid(self):
        ints = np.arange(1, self.n_int + 1, dtype=float)
        edges = np.geomspace(self.n_int + 0.5, self.i_max, int(self.per_decade * np.log10(self.i_max / self.n_int)) + 1)
        mid = np.sqrt(edges[:-1] * edges[1:])
        i = np.concatenate([ints, mid])
        w = np.concatenate([np.ones_like(ints), np.diff(edges)])
        lam = i ** -self.a
        return lam, w, i ** -self.b, self.sigma2 * lam ** self.m

    @property
    def nu(self):
        return (self.a + self.b - 1) / self.a

    @property
    def p(self):
        return 1 / self.a + 1 - self.m

    @property
    def gamma(self):
        """Exponent of the tuned peak lr with horizon, eta*(T) ~ T^-gamma, for averaged constant-lr training or
        a schedule that decays to zero (derived: noise sigma^2 S^p / T against bias S^-nu, S = eta T)."""
        return (self.p + self.nu - 1) / (self.p + self.nu)


def anytime_eta(t, eta0, t0, alpha):
    """eta_t for 1-indexed steps t: eta0 up to t0, then eta0 (t / t0)^-alpha (arrays broadcast)."""
    return eta0 * np.minimum(1.0, t0 / t) ** alpha


def simulate(spec: Spectrum, eta_fn, powers, checkpoints, n_sched):
    """Exact per-mode second-moment recursion for ``n_sched`` schedules at once.

    ``eta_fn(t)`` returns the step sizes (n_sched,) at 1-indexed step t. Returns a dict with arrays
    (n_checkpoints, n_sched, 1 + len(powers)) for the loss of the last iterate (column 0) and of each average,
    plus the variance part of the loss ('var': loss minus the loss of the mean path)."""
    lam, w, x0sq, sig2 = spec.grid()
    wl = 0.5 * w * lam
    S, R = n_sched, len(powers)
    r = np.asarray(powers, float)[None, :, None]
    mx = np.sqrt(x0sq)[None, :].repeat(S, 0)
    Sxx = x0sq[None, :].repeat(S, 0)
    ma = np.zeros((S, R, lam.size))
    Sxa = np.zeros_like(ma)
    Saa = np.zeros_like(ma)
    out = {"loss": [], "var": []}
    for t in range(1, max(checkpoints) + 1):
        eta = np.asarray(eta_fn(t), float)[:, None]
        k = 1.0 - eta * lam[None, :]
        c = (r + 1.0) / (t + r)
        mx = k * mx
        Sxx_new = k * k * Sxx + eta * eta * sig2[None, :]
        k3 = k[:, None, :]
        ma = (1 - c) * ma + c * mx[:, None, :]
        Saa = (1 - c) ** 2 * Saa + 2 * c * (1 - c) * k3 * Sxa + c * c * Sxx_new[:, None, :]
        Sxa = (1 - c) * k3 * Sxa + c * Sxx_new[:, None, :]
        Sxx = Sxx_new
        if t in checkpoints:
            last = Sxx @ wl
            avg = Saa @ wl
            out["loss"].append(np.concatenate([last[:, None], avg], axis=1))
            vlast = (Sxx - mx * mx) @ wl
            vavg = (Saa - ma * ma) @ wl
            out["var"].append(np.concatenate([vlast[:, None], vavg], axis=1))
    return {key: np.array(val) for key, val in out.items()}


def monte_carlo(spec: Spectrum, eta0, t0, alpha, r, checkpoints, paths, seed, n_modes=12):
    """Sampling check of `simulate` on the first ``n_modes`` integer modes (loss of last iterate and average)."""
    rng = np.random.default_rng(seed)
    i = np.arange(1, n_modes + 1, dtype=float)
    lam, x0, sig = i ** -spec.a, i ** (-spec.b / 2), np.sqrt(spec.sigma2 * i ** (-spec.a * spec.m))
    x = np.tile(x0, (paths, 1))
    avg = np.zeros_like(x)
    result = {}
    for t in range(1, max(checkpoints) + 1):
        eta = anytime_eta(t, eta0, t0, alpha)
        x = (1 - eta * lam) * x + eta * sig * rng.standard_normal(x.shape)
        c = (r + 1) / (t + r)
        avg = (1 - c) * avg + c * x
        if t in checkpoints:
            per_path_last = 0.5 * (lam * x ** 2).sum(1)
            per_path_avg = 0.5 * (lam * avg ** 2).sum(1)
            result[t] = (per_path_last.mean(), per_path_avg.mean(), per_path_avg.std() / np.sqrt(paths))
    return result


def exact_modes(spec: Spectrum, eta0, t0, alpha, r, checkpoints, n_modes=12):
    """`simulate`'s recursion on the same first ``n_modes`` integer modes, for the comparison."""
    small = Spectrum(spec.a, spec.b, spec.m, spec.sigma2, n_int=n_modes, per_decade=1, i_max=n_modes + 1.0001)
    lam, w, x0sq, sig2 = small.grid()
    keep = slice(0, n_modes)
    lam, x0sq, sig2 = lam[keep], x0sq[keep], sig2[keep]
    mx, Sxx, a_mean, Sxa, Saa = np.sqrt(x0sq), x0sq.copy(), np.zeros(n_modes), np.zeros(n_modes), np.zeros(n_modes)
    out = {}
    for t in range(1, max(checkpoints) + 1):
        eta = anytime_eta(t, eta0, t0, alpha)
        k = 1 - eta * lam
        c = (r + 1) / (t + r)
        mx = k * mx
        Sn = k * k * Sxx + eta * eta * sig2
        Saa = (1 - c) ** 2 * Saa + 2 * c * (1 - c) * k * Sxa + c * c * Sn
        Sxa = (1 - c) * k * Sxa + c * Sn
        Sxx = Sn
        if t in checkpoints:
            out[t] = (0.5 * (lam * Sxx).sum(), 0.5 * (lam * Saa).sum())
    return out


def bias_coefficient(r, alpha, nu, a):
    """B_r(alpha) in  bias(avg) = B_r S^-nu  (continuous time, t -> inf, pure power-law lr from t = 0).

    The mean of the average is x0 g(z), g(z) = (r + 1) int_0^1 u^r exp(-z u^(1-alpha)) du, z = lambda S(T)
    (the weights (r + 1) u^r du, u = s / T, and S(s) = S(T) u^(1-alpha)). With lambda = i^-a, x0^2 = i^-b the
    mode sum becomes S^-nu (1 / a) int z^(nu - 1) g(z)^2 dz, so B_r = (1 / 2a) int z^(nu-1) g^2 dz.
    r -> inf (the last iterate): B = Gamma(nu) 2^-nu / (2a). Large r: B_r / B_inf = 1 + nu (1 - alpha) / (r + 1)."""
    beta = 1 - alpha
    x = (np.arange(4000) + 0.5) / 4000
    u, du = x ** 4, 4 * x ** 3 / 4000
    lz = np.linspace(-14, 10, 400)
    gz = np.array([(r + 1) * np.sum(u ** r * np.exp(-np.exp(z) * u ** beta) * du) for z in lz])
    return np.trapezoid(np.exp(nu * lz) * gz ** 2, lz) / (2 * a)


def _noise_q(z, r, alpha, nq=1000, nx=500):
    """Q(z) of `noise_coefficient` by quadrature (midpoint in q, a graded grid in v - q for the exponential)."""
    beta = 1 - alpha
    q = (np.arange(nq) + 0.5) / nq
    x = (np.arange(nx) + 0.5) / nx
    dw = (1 - q)[:, None] * 4 * x[None, :] ** 3 / nx
    v = q[:, None] + (1 - q)[:, None] * x[None, :] ** 4
    G = (r + 1) * np.sum(v ** r * np.exp(-z * (v ** beta - q[:, None] ** beta)) * dw, axis=1)
    return beta ** 2 * np.mean(q ** (-2 * alpha) * G ** 2)


def noise_coefficient(r, alpha, spec: Spectrum):
    """N_r(alpha) in  noise(avg) = sigma^2 N_r S^p / (2 a T)  (continuous time, t -> infinity, alpha < 1/2).

    The noise of the average is int_0^T dW_u eta(u) sigma_i G(u), G(u) = int_u^T w(s) exp(-lambda (S(s) - S(u))) ds,
    so Var = sigma_i^2 S^2 T^-1 Q(z), Q(z) = (1 - alpha)^2 int_0^1 q^(-2 alpha) G(q)^2 dq (scaled variables as in
    `bias_coefficient`; the integral converges at q -> 0 only for alpha < 1/2: for alpha >= 1/2 the noise injected
    near the start of the power law is not forgotten by slow modes and the result depends on the switch time).
    Summing over modes, N_r = int z^(m - 1/a) Q(z) dz. For large z, Q -> (r + 1)^2 / (2 r + 1) / z^2: the
    Polyak-Ruppert cost of averaging with weights ~ s^r, sum w^2 T = (r + 1)^2 / (2 r + 1); the approach is
    slow (relative error ~ r / z), so the tail beyond the grid uses that limit."""
    if alpha >= 0.5:
        raise ValueError("the noise coefficient is finite only for alpha < 1/2 (the rest depends on the switch time)")
    m, a, p = spec.m, spec.a, spec.p
    rho = (r + 1) ** 2 / (2 * r + 1)
    lz = np.linspace(-9, np.log(3e5), 130)
    q = np.array([_noise_q(np.exp(z), r, alpha) for z in lz])
    integrand = np.exp(lz * (m - 1 / a + 1)) * q
    body = np.trapezoid(integrand, lz)
    low = q[0] * np.exp(lz[0] * (m - 1 / a + 1)) / (m - 1 / a + 1) if m - 1 / a + 1 > 0 else 0.0
    high = rho * np.exp(-lz[-1] * p) / p
    return body + low + high


POWERS = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 64.0, 1e4)   # 1e4 ~ the last iterate


def with_scale(spec: Spectrum, **changes) -> Spectrum:
    return Spectrum(**{**spec.__dict__, **changes})


def tune_noise_scale(spec: Spectrum, alpha, t0=1.0, horizon=3000, target=0.1, power=2.0):
    """Rescale sigma^2 so that the tuned level eta0 sits near ``target`` (< 1 / lambda_1: the discrete steps stay
    stable and the continuum asymptotics apply). A pure units choice: the optimum e* ~ sigma^(-2 / (p + nu)) only
    moves along that scaling, and r_opt does not depend on it when e is tuned (derived in the module docstring)."""
    for _ in range(3):
        etas = np.geomspace(0.003, 0.45, 14)
        loss = simulate(spec, lambda t: anytime_eta(float(t), etas, t0, alpha), [power], {horizon}, len(etas))["loss"][0, :, 1]
        e_star = etas[np.argmin(loss)]
        if 0.5 < e_star / target < 2:
            break
        spec = with_scale(spec, sigma2=spec.sigma2 * (e_star / target) ** (spec.p + spec.nu))
    return spec


def tuned_power(spec: Spectrum, alpha, horizons, t0=1.0, powers=POWERS, n_eta=17):
    """For each horizon T: the loss of the average at the best eta0 for each r (parabola refined in log eta0),
    and the optimal r. The scale of sigma^2 must already be tuned (`tune_noise_scale`)."""
    etas0 = np.geomspace(0.02, 0.4, n_eta)
    out = simulate(spec, lambda t: anytime_eta(float(t), etas0, t0, alpha), powers, set(horizons), n_eta)["loss"]
    table = []
    for ci, horizon in enumerate(sorted(horizons)):
        best, at = [], []
        for j in range(len(powers)):
            col = np.log(out[ci, :, 1 + j])
            k = int(np.clip(np.argmin(col), 1, n_eta - 2))
            x = np.log(etas0[k - 1:k + 2])
            c2, c1, c0 = np.polyfit(x, col[k - 1:k + 2], 2)
            best.append(np.exp(c0 - c1 ** 2 / (4 * c2)) if c2 > 0 else np.exp(col.min()))
            at.append(int(np.argmin(col)))
        best = np.array(best)
        k = int(np.argmin(best))
        within = [powers[j] for j in range(len(powers)) if best[j] <= 1.01 * best[k]]
        table.append({"T": horizon, "r_opt": powers[k], "within_1pct": (min(within), max(within)),
                      "loss_over_best": dict(zip(powers, best / best[k])),
                      "last_iterate_over_best": out[ci, :, 0].min() / best[k],
                      "eta_index": at[k], "interior": 0 < at[k] < n_eta - 1})
    return table


def check_monte_carlo(seeds, paths):
    spec = Spectrum(a=1.5, b=1.2, m=1.0)
    eta0, t0, alpha, r = 0.3, 50, 0.5, 8.0
    cps = (200, 1000, 4000)
    exact = exact_modes(spec, eta0, t0, alpha, r, cps)
    print("exact recursion vs Monte Carlo (12 modes, loss of last iterate / of average; +- s.e.m. of the average)")
    for seed in seeds:
        mc = monte_carlo(spec, eta0, t0, alpha, r, cps, paths, seed)
        for t in cps:
            print(f"  seed {seed} t {t}: last exact {exact[t][0]:.5f} mc {mc[t][0]:.5f} | avg exact {exact[t][1]:.5f} "
                  f"mc {mc[t][1]:.5f} +- {mc[t][2]:.5f} ({(mc[t][1] - exact[t][1]) / mc[t][2]:+.1f} s.e.m.)")


def check_asymptotics():
    """Exact recursion vs the continuum coefficients B_r, N_r (pure power-law lr from t = 1, alpha < 1/2)."""
    spec, alpha, e = Spectrum(a=1.2, b=1.2, m=1.0), 0.3, 0.5
    powers, cps = [2.0, 8.0, 32.0], [3000, 30000, 100000]
    out = simulate(spec, lambda t: anytime_eta(float(t), np.array([e]), 1.0, alpha), powers, set(cps), 1)
    print("exact recursion vs asymptotic coefficients (a 1.2, b 1.2, m 1, alpha 0.3, eta = 0.5 t^-0.3)")
    for ci, T in enumerate(cps):
        S = e * T ** (1 - alpha) / (1 - alpha)
        for j, r in enumerate(powers):
            bias = bias_coefficient(r, alpha, spec.nu, spec.a) * S ** -spec.nu
            noise = spec.sigma2 * noise_coefficient(r, alpha, spec) * S ** spec.p / (2 * spec.a * T)
            eb = out["loss"][ci, 0, 1 + j] - out["var"][ci, 0, 1 + j]
            en = out["var"][ci, 0, 1 + j]
            print(f"  T {T:6d} r {r:4.0f}: bias exact {eb:.4g} formula {bias:.4g} ({bias / eb - 1:+.1%}) | "
                  f"noise exact {en:.4g} formula {noise:.4g} ({noise / en - 1:+.1%})")


def table_optimal_power(alpha=0.4, horizon=3000):
    """r_opt (eta0 tuned per r) over the noise exponent m, spectrum exponent a and target exponent b."""
    print(f"optimal r, alpha {alpha}, T {horizon}, switch t0 = 1 (r = 10000 means the last iterate is as good)")
    for m in (0.0, 0.5, 0.75, 1.0):
        for a in (1.2, 1.5, 2.0):
            for b in (0.6, 1.2, 2.4):
                spec = tune_noise_scale(Spectrum(a=a, b=b, m=m), alpha, 1.0)
                row = tuned_power(spec, alpha, [horizon], 1.0, n_eta=13)[0]
                print(f"  m {m} a {a} b {b} p {spec.p:.2f} gamma {spec.gamma:.3f}: r_opt {row['r_opt']:g} "
                      f"within 1% {row['within_1pct']} | loss/best at r=2: {row['loss_over_best'][2.0]:.3f}, r=8: "
                      f"{row['loss_over_best'][8.0]:.3f}, last iterate {row['last_iterate_over_best']:.3f} "
                      f"(eta0 interior: {row['interior']})")


def table_alpha_switch():
    """r_opt against alpha and the switch time t0 (m = 1, a = 1.5, b = 1.2), eta0 tuned."""
    print("optimal r vs alpha and switch time t0 (m 1, a 1.5, b 1.2)")
    for alpha, t0 in ((0.4, 1.0), (0.5, 1.0), (0.5, 100.0), (0.5, 300.0)):
        spec = tune_noise_scale(Spectrum(a=1.5, b=1.2, m=1.0), alpha, t0)
        for row in tuned_power(spec, alpha, [1000, 3000, 10000], t0):
            print(f"  alpha {alpha} t0 {t0:g} T {row['T']}: r_opt {row['r_opt']:g} within 1% {row['within_1pct']}, "
                  f"r=8 costs {row['loss_over_best'][8.0] - 1:+.1%}, last iterate {row['last_iterate_over_best'] - 1:+.1%}")


def table_asymptotic_power():
    """r_opt from the continuum coefficients (tuned level): at fixed T the loss is B_r S^-nu + K N_r S^p, so the
    optimum over S gives L* ~ B_r^p N_r^nu and r_opt = argmin_r B_r^p N_r^nu, independent of sigma, T and the
    scale of x0 (alpha < 1/2 only)."""
    powers = np.array([0.0, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 32, 64])
    print("asymptotic r_opt = argmin B_r^p N_r^nu (continuum, T -> infinity)")
    for alpha in (0.2, 0.35, 0.45):
        for a, b, m in ((1.2, 1.2, 1.0), (1.5, 1.2, 1.0), (2.0, 1.2, 1.0), (1.5, 1.2, 0.0)):
            spec = Spectrum(a=a, b=b, m=m)
            B = np.array([bias_coefficient(r, alpha, spec.nu, a) for r in powers])
            N = np.array([noise_coefficient(r, alpha, spec) for r in powers])
            objective = spec.p * np.log(B) + spec.nu * np.log(N)
            k = int(np.argmin(objective))
            cost = {r: np.exp((objective[list(powers).index(r)] - objective[k]) / (spec.p + spec.nu)) - 1 for r in (2, 8, 16)}
            print(f"  alpha {alpha} a {a} b {b} m {m} (p {spec.p:.2f}): r_opt {powers[k]:g}; excess loss at r = 2, 8, 16: "
                  + ", ".join(f"{cost[r]:+.1%}" for r in (2, 8, 16)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", default="check,asymptotics")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--paths", type=int, default=10000)
    args = ap.parse_args()
    sections = args.section.split(",")
    if "check" in sections:
        check_monte_carlo([int(x) for x in args.seeds.split(",")], args.paths)
    if "asymptotics" in sections:
        check_asymptotics()
    if "table" in sections:
        table_optimal_power()
    if "switch" in sections:
        table_alpha_switch()
    if "asymptotic" in sections:
        table_asymptotic_power()


if __name__ == "__main__":
    main()
