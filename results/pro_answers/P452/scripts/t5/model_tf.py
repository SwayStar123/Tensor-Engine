"""P452 T5: Models T (trained readout) and F (frozen readout), exact finite-n training.

Rows (R_i, u_i) iid, R ~ N(0,1), u ~ U(0,1). y = 1 + alpha*u + c, f = <R, y>/n, loss (f-1)^2/2.
c (and R in model T) by sign descent with lr t; alpha by bias-corrected Adam (eps outside the root),
'sign' = Adam with beta1 = beta2 = 0, i.e. g/(|g|+eps). S_k = <y_{k-1} - y_0, u - mean(u)>.
Usage: python3 model_tf.py   (seeds fixed below; prints the tables quoted in T5.md)
"""
import numpy as np
from scipy.stats import norm, kstest

T_LR = 0.3
EU2, MU, VU = 1 / 3, 0.5, 1 / 12          # E u^2, E u, Var u for U(0,1)
A = np.sqrt(2 / np.pi)                    # E|R|


def adam_q(hist, eps, b1, b2):
    m = len(hist)
    l = np.arange(1, m + 1)
    a = (1 - b1) * b1 ** (m - l) / (1 - b1 ** m)
    b = (1 - b2) * b2 ** (m - l) / (1 - b2 ** m)
    h = np.asarray(hist)
    return (a @ h) / (np.sqrt(b @ h ** 2) + eps)


def rho(a, b):
    return np.mean(a * b) / (np.sqrt(np.mean(a ** 2)) * np.sqrt(np.mean(b ** 2)))


def run(n, variant, opt, eps, K, t, seed):
    rng = np.random.default_rng(seed)
    R0 = rng.standard_normal(n)
    u = rng.random(n)
    b1, b2 = opt
    R, c, alpha = R0.copy(), np.zeros(n), 0.0
    y0 = np.ones(n)
    hist, alphas, ys = [], [0.0], [y0]
    for _ in range(K):
        y = 1 + alpha * u + c
        chi = np.mean(R * y) - 1
        hist.append(chi * np.mean(R * u))
        dR = -t * np.sign(chi) * np.sign(y)
        dc = -t * np.sign(chi) * np.sign(R)
        alpha = alpha - t * adam_q(hist, eps, b1, b2)
        c = c + dc
        if variant == "T":
            R = R + dR
        alphas.append(alpha)
        ys.append(1 + alpha * u + c)
    b = u - u.mean()
    rhos = {k: rho(ys[k - 1] - y0, b) for k in range(2, K + 1)}
    xi = np.sum(R0 * u) / np.sqrt(n)
    return xi, alphas, rhos


def qcoef(chis, b1, b2):
    """Q_0 of a deterministic history and its eps-damped numerator sum_l a_l chi_l."""
    m = len(chis)
    l = np.arange(1, m + 1)
    a = (1 - b1) * b1 ** (m - l) / (1 - b1 ** m)
    b = (1 - b2) * b2 ** (m - l) / (1 - b2 ** m)
    ch = np.asarray(chis)
    return a @ ch / np.sqrt(b @ ch ** 2), a @ ch, np.sqrt(b @ ch ** 2)


def rho_from_alpha(al, kk, t, variant):
    """Limit rho_k from the limit alpha_{k-1} (descent regime, all chi < 0)."""
    if variant == "F":
        return al * VU / (np.sqrt(al ** 2 * EU2 + t ** 2 * (kk - 1) ** 2) * np.sqrt(VU))
    # model T, k = 2: c_1 = t sign R; k = 3: c_2 = t(sign R + sign(R+t))
    if kk == 2:
        return al * VU / (np.sqrt(al ** 2 * EU2 + t ** 2) * np.sqrt(VU))
    ec, ec2 = t * (2 * norm.cdf(t) - 1), t ** 2 * (2 + 4 * norm.cdf(-t))
    return al * VU / (np.sqrt(al ** 2 * EU2 + 2 * al * MU * ec + ec2) * np.sqrt(VU))


OPTS = {"sign": (0.0, 0.0), "adam": (0.9, 0.999)}
REG = {"a": lambda n: 1.0 / n, "b": lambda n: 1.0 / np.sqrt(n), "c": lambda n: n ** -0.25,
       "d": lambda n: 0.5, "e": lambda n: n ** 0.25}


def table(variant, K, ns, seeds):
    t = T_LR
    print(f"\n=== model {variant}, t = {t}, K = {K} ===")
    for oname, (b1, b2) in OPTS.items():
        for rname, ef in REG.items():
            for n in ns:
                rows = [run(n, variant, (b1, b2), ef(n), K, t, 1000 * s + 7) for s in range(seeds)]
                xi = np.array([r[0] for r in rows])
                al = np.array([r[1] for r in rows])
                rh = {k: np.array([r[2][k] for r in rows]) for k in range(2, K + 1)}
                e = ef(n)
                line = f"{oname:4s} ({rname}) n={n:>7d} "
                line += " ".join(f"rho{k}: med|.|={np.median(np.abs(rh[k])):.4f} "
                                 f"min|.|={np.min(np.abs(rh[k])):.4f}" for k in range(2, K + 1))
                if rname in "cde":
                    line += f" | sqrt(n)|rho2| med={np.sqrt(n) * np.median(np.abs(rh[2])):.3f}"
                if rname == "c":
                    z = np.sqrt(n) * e * rh[2]
                    line += f" | sqrt(n) e rho2: sd={z.std():.4f} corr(xi)={np.corrcoef(z, xi)[0, 1]:.4f}"
                    if variant == "F":
                        for k in range(3, K + 1):
                            zk = np.sqrt(n) * e * rh[k]
                            line += f" | k={k} sd={zk.std():.4f}"
                print(line)
    return


def predictions_F(K, t):
    chis = [l * t * A - 1 for l in range(K)]
    print("\nModel F limits (descent): chi_bar =", np.round(chis, 4))
    for oname, (b1, b2) in OPTS.items():
        Ak = Bk = 0.0
        for k in range(2, K + 1):
            q0, num, _ = qcoef(chis[:k - 1], b1, b2)
            Ak += abs(q0)
            Bk += abs(num)
            r_a = rho_from_alpha(t * Ak, k, t, "F")
            print(f"  {oname} k={k}: regime (a) |rho_k| -> {r_a:.4f};"
                  f" regime (c) sd of sqrt(n) e rho_k -> {Bk * np.sqrt(VU) * np.sqrt(EU2) / (k - 1):.4f}")


def predictions_T(t):
    print("\nModel T limits (descent), k = 2, 3:")
    for oname, (b1, b2) in OPTS.items():
        kap2 = (1 / (1 + b1)) / np.sqrt(1 / (1 + b2)) if oname == "adam" else 1.0
        r2 = rho_from_alpha(t, 2, t, "T")
        print(f"  {oname}: kappa2 = {kap2:.4f}; (a) rho2 -> +-{r2:.4f};"
              f" (a) rho3 -> {rho_from_alpha(t * (1 + kap2), 3, t, 'T'):.4f} / {rho_from_alpha(t * (-1 + kap2), 3, t, 'T'):.4f};"
              f" (c) rho3 -> {rho_from_alpha(t * kap2, 3, t, 'T'):.4f}")
        # regime (d), e_bar = 0.5: alpha_2 -> t a2 |g1| / (sqrt(b2)|g1| + 0.5), g1 = chi1 t m_u
        a2 = 1 / (1 + b1) if oname == "adam" else 1.0
        sb2 = np.sqrt(1 / (1 + b2)) if oname == "adam" else 1.0
        g1 = (t * (1 + A) - 1) * t * MU
        al = t * a2 * abs(g1) / (sb2 * abs(g1) + 0.5)
        print(f"        (d) e=0.5: alpha2/t -> {al / t:.4f}, rho3 -> {rho_from_alpha(al, 3, t, 'T'):.4f};"
              f" (c) sd of sqrt(n) e rho2 -> {np.sqrt(VU * EU2):.4f}")


def law_b(n=100000, seeds=400, eps_tilde=1.0):
    """Regime (b): alpha_1/t vs xi/(|xi|+eps~), xi ~ N(0, E u^2)."""
    vals = []
    for s in range(seeds):
        rng = np.random.default_rng(5000 + s)
        R, u = rng.standard_normal(n), rng.random(n)
        chi = np.mean(R) - 1
        g = chi * np.mean(R * u)
        vals.append(-g / (abs(g) + eps_tilde / np.sqrt(n)))
    vals = np.array(vals)
    s = np.sqrt(EU2)

    def cdf(x):
        x = np.asarray(x)
        z = eps_tilde * x / (1 - np.abs(x))
        return norm.cdf(z / s)
    ks = kstest(vals, cdf)
    print(f"\nregime (b), n={n}, {seeds} seeds: KS of alpha_1/t vs xi/(|xi|+1): stat={ks.statistic:.4f} p={ks.pvalue:.3f};"
          f" min|alpha_1/t|={np.min(np.abs(vals)):.4f}, P(>0)={np.mean(vals > 0):.3f}")


if __name__ == "__main__":
    predictions_T(T_LR)
    predictions_F(5, T_LR)
    table("T", 3, [10 ** 4, 10 ** 5, 10 ** 6], 12)
    table("F", 4, [10 ** 4, 10 ** 5, 10 ** 6], 12)
    law_b()
