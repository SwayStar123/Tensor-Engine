"""F200-T26 check: a softmax / mean pool of normalised, equicorrelated positions (numpy only).

Model (REPORT.md): N positions h_s in R^d, |h_s|^2 = d, <h_s, h_t> = rho d (exact Gram C = (1 - rho) I + rho 11^T),
fresh Gaussian value map V (d_v x d) and logit map w (1 x d), z = sigma w h / sqrt(d), p = softmax(z), out = sum p_s V h_s.
Reference: 1-D Gamma-integral quadrature of the i.i.d. softmax moments at RMS sigma sqrt(1 - rho) (no simulation).
Measured: Monte Carlo of the model, with a real SGD step on V and w for the output's change.
Negative controls: the independent reading (rho ignored) must miss wherever rho > 0, and agree at rho = 0."""
import math
import sys

import numpy as np

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(120)
GH_W = GH_W / GH_W.sum()
T = np.exp(np.linspace(-40.0, 40.0, 16001))          # log grid for the Gamma integral's t


def iid_moment(powers, n, s):
    """E prod_j p_j^l_j over n i.i.d. N(0, s^2) scores: Gamma(L)^-1 int t^(L-1) prod phi_l_j phi_0^(n-k) dt."""
    if s == 0:
        return n ** -float(sum(powers))
    e = np.exp(s * GH_X)

    def phi(l):
        return (GH_W * np.exp(l * s * GH_X - np.outer(T, e))).sum(axis=1)
    total = sum(powers)
    f = T ** total * phi(0) ** (n - len(powers))      # dt = t dlog t
    for l in powers:
        f = f * phi(l)
    return float(np.trapezoid(f, np.log(T)) / math.gamma(total))


def iid_stats(n, s):
    """S2 = E sum p^2, S22 = E (sum p^2)^2, TJ = E tr J^2 (J = diag p - p p^T) at i.i.d. RMS s."""
    p2, p3, p4 = (n * iid_moment((l,), n, s) for l in (2, 3, 4))
    s22 = p4 + n * (n - 1) * iid_moment((2, 2), n, s)
    return p2, s22, p2 - 2 * p3 + s22


def predict(n, rho, sigma, read_rho=True):
    """Derived rule (read_rho) or the independent reading (control: rho ignored)."""
    r = rho if read_rho else 0.0
    s2, s22, tj = iid_stats(n, sigma * math.sqrt(1 - r))
    power = (1 - r) * s2 + r
    fourth = (1 - r) ** 2 * s22 + 2 * r * (1 - r) * s2 + r ** 2
    return {"power": power, "kurt": 3 * fourth / power ** 2, "value_step": power, "logit_step": (1 - r) ** 2 * tj,
            "out_corr": r / power}


def positions(rng, blocks, n, d, rho):
    """blocks x n positions of exact Gram d ((1 - rho) I + rho 11^T) within and d rho across blocks."""
    m = blocks * n
    c = (1 - rho) * np.eye(m) + rho
    q, _ = np.linalg.qr(rng.standard_normal((d, m)))
    return (np.linalg.cholesky(c) @ q.T * math.sqrt(d)).reshape(blocks, n, d)


def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def simulate(rng, n, rho, sigma, d=64, dv=48, draws=20000, lr=1e-4):
    acc = {k: [] for k in ("power", "fourth", "value_step", "logit_step", "cross")}
    for _ in range(draws):
        h = positions(rng, 2, n, d, rho)
        v, w = rng.standard_normal((dv, d)) / math.sqrt(d), rng.standard_normal(d) / math.sqrt(d)
        g = rng.standard_normal(dv)

        def forward(v, w):
            p = softmax(sigma * h @ w)
            return p, np.einsum("bs,bsd->bd", p, h) @ v.T
        p, out = forward(v, w)
        acc["power"].append((out[0] ** 2).mean())
        acc["fourth"].append((out[0] ** 4).mean())
        acc["cross"].append((out[0] * out[1]).mean())
        # loss = <g, out[0]>; SGD on each map alone, the change projected on -g and normalised by lr d |g|^2
        pooled = p[0] @ h[0]
        vals = h[0] @ v.T
        dz = p[0] * ((vals - out[0]) @ g)
        norm = lr * d * (g @ g)
        acc["value_step"].append(-(forward(v - lr * np.outer(g, pooled), w)[1][0] - out[0]) @ g / norm)
        acc["logit_step"].append(-(forward(v, w - lr * sigma * dz @ h[0])[1][0] - out[0]) @ g / (norm * sigma ** 2)
                                 if sigma else 0.0)
    mean = {k: float(np.mean(x)) for k, x in acc.items()}
    err = {k: float(np.std(x) / math.sqrt(draws)) for k, x in acc.items()}
    got = {"power": mean["power"], "kurt": mean["fourth"] / mean["power"] ** 2, "value_step": mean["value_step"],
           "logit_step": mean["logit_step"], "out_corr": mean["cross"] / mean["power"]}
    # delta-method standard errors; the floor covers float roundoff where a statistic is deterministic (zero logits)
    se = {"power": err["power"], "value_step": err["value_step"], "logit_step": err["logit_step"],
          "kurt": got["kurt"] * (err["fourth"] / mean["fourth"] + 2 * err["power"] / mean["power"]),
          "out_corr": (err["cross"] + abs(got["out_corr"]) * err["power"]) / mean["power"]}
    return got, {k: x + 1e-7 for k, x in se.items()}


def mean_pool_any_gram(rng, n=8, d=64, draws=4000):
    """Zero logits, a non-equicorrelated Gram: the power is 1^T C 1 / n^2, i.e. the mean pair correlation's count."""
    a = rng.standard_normal((n, 3)) + np.array([1.5, 0.0, 0.0])        # a common part plus unequal pairs
    c = a @ a.T + 0.5 * np.eye(n)
    scale = np.sqrt(np.diag(c))
    c = c / np.outer(scale, scale)
    rho_bar = (c.sum() - n) / (n * (n - 1))
    q, _ = np.linalg.qr(rng.standard_normal((d, n)))
    h = np.linalg.cholesky(c) @ q.T * math.sqrt(d)
    power = np.mean([((h.mean(axis=0) @ (rng.standard_normal((48, d)) / math.sqrt(d)).T) ** 2).mean()
                     for _ in range(draws)])
    return float(power), (1 + (n - 1) * rho_bar) / n, 1 / n, float(rho_bar)


def main():
    rng = np.random.default_rng(26)
    failures = []
    sweep = [(8, 0.0, 0.0), (8, 0.3, 0.0), (16, 0.6, 0.0), (8, 0.0, 1.5), (8, 0.3, 1.5), (4, 0.6, 2.5), (16, 0.3, 1.0)]
    print("N  rho  sigma | quantity     measured   derived (z)      independent (z)")
    for n, rho, sigma in sweep:
        got, se = simulate(rng, n, rho, sigma)
        rule, control = predict(n, rho, sigma), predict(n, rho, sigma, read_rho=False)
        for k in got:
            if k == "logit_step" and sigma == 0:
                continue
            z_rule, z_ctrl = abs(got[k] - rule[k]) / se[k], abs(got[k] - control[k]) / se[k]
            print(f"{n:<2} {rho:<4} {sigma:<5} | {k:<11} {got[k]:9.5f}  {rule[k]:9.5f} ({z_rule:5.1f})  "
                  f"{control[k]:9.5f} ({z_ctrl:7.1f})")
            if z_rule > 4:
                failures.append(f"derived rule misses {k} at {(n, rho, sigma)}: z = {z_rule:.1f}")
            differs = not math.isclose(rule[k], control[k], rel_tol=1e-3, abs_tol=1e-3)
            if rho > 0 and k != "kurt" and not differs:
                failures.append(f"control equals the rule for {k} at {(n, rho, sigma)}: it has no power")
            if differs and z_ctrl < 8:
                failures.append(f"control not rejected for {k} at {(n, rho, sigma)}: z = {z_ctrl:.1f}")
            if not differs and z_ctrl > 4:
                failures.append(f"control fails at rho = 0 for {k} at {(n, rho, sigma)}: z = {z_ctrl:.1f}")
        n_eff = 1 / rule["power"]
        if sigma == 0 and not math.isclose(n_eff, n / (1 + (n - 1) * rho), rel_tol=1e-12):
            failures.append(f"effective count at {(n, rho)}")
    power, rule, independent, rho_bar = mean_pool_any_gram(rng)
    print(f"mean pool, general Gram (mean rho {rho_bar:.3f}): measured {power:.5f}, derived {rule:.5f}, "
          f"independent {independent:.5f}")
    if abs(power / rule - 1) > 0.02:
        failures.append("mean pool over a general Gram misses (1 + (N - 1) mean rho) / N")
    if abs(power / independent - 1) < 0.2:
        failures.append("mean-pool control not rejected")
    print("\n".join(failures) if failures else "ALL CHECKS PASS")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
