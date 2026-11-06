"""Slope, bend and null statistics for the duration exponent from per-T seed optima of log2 peak lr."""
from __future__ import annotations

import numpy as np
from scipy.stats import t as student

LEVEL = 0.05
CAP_SLOPE = 0.5        # the engine's derived exponent after the cap


def q_of_gamma(g):
    """Spectrum-endpoint exponent q of the cosine gamma, inverting gamma = (3q - 2)/(3q + 1)."""
    return (2 + g) / (3 * (1 - g))


def gamma_linear(q):
    return (2 * q - 1) / (2 * q + 1)


def gamma_constant(q):
    return q / (q + 1)


def schedule(name, u):
    """Decay factor at progress u in [0, 1]; s(1 - v) ~ v^p with p = 2 (cosine), 1 (linear), 0 (constant)."""
    return {"cosine": lambda: 0.5 * (1 + np.cos(np.pi * u)), "linear": lambda: 1 - u, "constant": lambda: 1.0 + 0 * u}[name]()


class Design:
    """Every linear slope statistic of the per-T means as one matrix: window slopes, the full-range slope and the trend."""

    def __init__(self, x, se, n, spans=(1, 2)):
        x, se = np.asarray(x, float), np.asarray(se, float)
        self.x, self.se, self.n = x, se, np.asarray(n)
        pairs = [(i, i + k) for k in spans for i in range(len(x) - k)]
        rows = []
        for i, j in pairs:
            row = np.zeros(len(x))
            row[i], row[j] = 1 / (x[j] - x[i]), -1 / (x[j] - x[i])    # gamma = -(m_j - m_i) / (x_j - x_i)
            rows.append(row)
        self.labels = [f"{2 ** x[i]:g}->{2 ** x[j]:g}" for i, j in pairs]
        self.mid = np.array([(x[i] + x[j]) / 2 for i, j in pairs])
        if len(x) >= 2:
            self.labels.append("full")
            rows.append(-(x - x.mean()) / np.sum((x - x.mean()) ** 2))
        adjacent = [r for r, (i, j) in zip(rows, pairs) if j == i + 1]
        if len(adjacent) >= 2:
            mid = np.array([(x[i] + x[i + 1]) / 2 for i in range(len(adjacent))])
            w = 1 / np.array([np.sum(r ** 2 * se ** 2) for r in adjacent])
            c = w * (mid - np.average(mid, weights=w)) / np.sum(w * (mid - np.average(mid, weights=w)) ** 2)
            self.labels.append("trend")
            rows.append(c @ np.array(adjacent))
        self.L = np.array(rows)
        self.sd = np.sqrt(np.sum(self.L ** 2 * se ** 2, axis=1))
        terms = self.L ** 2 * se ** 2
        self.df = terms.sum(1) ** 2 / np.sum(terms ** 2 / np.maximum(self.n - 1, 1), axis=1)   # Welch-Satterthwaite

    def values(self, m):
        return self.L @ m

    def t_halfwidth(self):
        return student.ppf(1 - LEVEL / 2, self.df) * self.sd


def moments(optima):
    """Sorted Ts, log2 T, per-T mean, standard error and seed count of {T: seed optima}."""
    Ts = np.array(sorted(optima))
    mean = np.array([np.mean(optima[T]) for T in Ts])
    se = np.array([np.std(optima[T], ddof=1) / np.sqrt(len(optima[T])) for T in Ts])
    return Ts, np.log2(Ts), mean, se, np.array([len(optima[T]) for T in Ts])


def resampled_means(optima, rng, centred):
    """Per-T means of seeds resampled with replacement; centred: residuals about each T's mean (the null of no T effect)."""
    out = []
    for T in sorted(optima):
        v = np.asarray(optima[T], float)
        if centred:
            v = (v - v.mean()) * np.sqrt(len(v) / (len(v) - 1))
        out.append(rng.choice(v, len(v)).mean())
    return np.array(out)


def band(draws, level=LEVEL):
    return np.quantile(draws, [level / 2, 1 - level / 2], axis=0)


def slope_report(optima, draws=2000, seed=0):
    """Per statistic: value, t CI, seed-bootstrap CI, null bands (seed-resampled and parametric) and whether it is outside the wider one."""
    Ts, x, m, se, n = moments(optima)
    design = Design(x, se, n)
    rng = np.random.default_rng(seed)
    value = design.values(m)
    boot = band(np.array([design.values(resampled_means(optima, rng, False)) for _ in range(draws)]))
    null = band(np.array([design.values(resampled_means(optima, rng, True)) for _ in range(draws)]))
    half = design.t_halfwidth()
    lo, hi = np.minimum(null[0], -half), np.maximum(null[1], half)
    return [{"label": lab, "value": float(v), "se": float(s), "ci_t": [float(v - h), float(v + h)],
             "ci_boot": [float(b0), float(b1)], "null_resample": [float(a), float(b)],
             "null_param": [float(-h), float(h)], "outside_null": bool(v < l or v > u)}
            for lab, v, s, h, b0, b1, a, b, l, u in zip(design.labels, value, design.sd, half, *boot, *null, lo, hi)]


def fit_power(x, y, se):
    """Weighted line y = a - gamma x: (prediction, chi2, gamma)."""
    slope, intercept = np.polyfit(x, y, 1, w=1 / se)
    pred = intercept + slope * x
    return pred, float(np.sum(((y - pred) / se) ** 2)), float(-slope)


def fit_cap(x, y, se, points=401):
    """Weighted y = min(c, a - CAP_SLOPE x), profiled over the break: (prediction, chi2, log2 break T)."""
    w = 1 / se ** 2
    breaks = np.linspace(x.min(), x.max(), points)
    tail = CAP_SLOPE * np.maximum(x[None] - breaks[:, None], 0)
    c = ((y + tail) * w).sum(1) / w.sum()
    chi2 = (w * (y - (c[:, None] - tail)) ** 2).sum(1)
    k = int(np.argmin(chi2))
    return c[k] - tail[k], float(chi2[k]), float(breaks[k])


def _bend(design, x, m, se):
    power, cap = fit_power(x, m, se), fit_cap(x, m, se)
    trend = design.values(m)[-1]
    return power, cap, power[1] - cap[1], trend


def model_comparison(optima, draws=500, seed=0):
    """Power law against the cap model on the per-T means (pooled seed sd, assumed equal across T), each calibrated by
    parametric bootstrap around both fits."""
    Ts, x, m, _, n = moments(optima)
    sd = np.sqrt(sum(np.var(optima[T], ddof=1) * (len(optima[T]) - 1) for T in Ts) / np.sum(n - 1))
    se = sd / np.sqrt(n)
    design = Design(x, se, n)
    power, cap, dss, trend = _bend(design, x, m, se)
    rng = np.random.default_rng(seed)

    def simulate(centre):
        sims = [_bend(design, x, centre + rng.normal(0, se), se) for _ in range(draws)]
        return np.array([s[2] for s in sims]), np.array([s[3] for s in sims])

    (dss_p, trend_p), (dss_c, trend_c) = simulate(power[0]), simulate(cap[0])
    dss_thr, trend_thr = np.quantile(dss_p, 1 - LEVEL), np.quantile(trend_p, 1 - LEVEL)
    return {"gamma_power": power[2], "ss_power": power[1], "ss_cap": cap[1], "break_T": float(2 ** cap[2]),
            "delta_ss": float(dss), "trend": float(trend),
            "p_delta_ss_under_power": float(np.mean(dss_p >= dss)), "p_trend_under_power": float(np.mean(trend_p >= trend)),
            "power_of_delta_ss": float(np.mean(dss_c > dss_thr)), "power_of_trend": float(np.mean(trend_c > trend_thr)),
            "cap_preferred_under_cap": float(np.mean(dss_c > 0)), "power_preferred_under_power": float(np.mean(dss_p < 0))}
