"""Statistics for the duration exponent. Primary: the optimum of the seed-median loss curve at each T, with a seed bootstrap
(whole seed indices, shared across Ts) for every slope and the bend test; robust to a seed landing in a slow optimisation mode
at some lrs. Secondary: seed s shares its init and batch stream at every T, so each seed has its own trajectory
log2 eta*_s(T); statistics are computed per seed and inferred over seeds (t, n - 1 df), not robust to that mode."""
from __future__ import annotations

import numpy as np
from scipy.stats import binom, t as student

LEVEL = 0.05
MIN_SEEDS = 3          # seeds per T for any interval or test
DEFAULT_INTERVAL = ("percentile", "jackknife_t")   # excludes_0 / excludes_half need every one to exclude; each calibrated (see the test)
CAP_SLOPE = 0.5        # the engine's fixed-horizon SDE exponent (tensor_engine/sde.py), the slope after the cap
HALF = 0.5             # the sweep grid spacing in log2 lr


# p23's conditional hypothesis (spectrum endpoint exponent q), not verified: only these maps' arithmetic is tested.
def q_of_gamma(g):
    """Spectrum-endpoint exponent q of the cosine gamma, inverting gamma = (3q - 2)/(3q + 1)."""
    return (2 + g) / (3 * (1 - g))


ENDPOINT = {"cosine": 2, "linear": 1, "constant": 0}     # p: s(1 - v) ~ v^p near the end of the schedule


def gamma_of_q(q, p):
    """p23 Theorem 5's duration exponent ((p + 1) q - p)/((p + 1) q + 1) for endpoint order p."""
    return ((p + 1) * q - p) / ((p + 1) * q + 1)


def schedule(name, u):
    """Decay factor at progress u in [0, 1]; s(1 - v) ~ v^ENDPOINT[name]."""
    return {"cosine": lambda: 0.5 * (1 + np.cos(np.pi * u)), "linear": lambda: 1 - u, "constant": lambda: 1.0 + 0 * u}[name]()


def contrasts(x, spans=(1, 2)):
    """Labels and the matrix of linear gamma statistics of a trajectory over log2 T = x: window slopes over 1 and 2 steps,
    the full-range least-squares slope and, from three points, the trend of the adjacent local slopes against midpoint."""
    x = np.asarray(x, float)
    rows, labels, adjacent = [], [], []
    for k in spans:
        for i in range(len(x) - k):
            row = np.zeros(len(x))
            row[i], row[i + k] = 1 / (x[i + k] - x[i]), -1 / (x[i + k] - x[i])    # gamma = -(y_j - y_i) / (x_j - x_i)
            rows.append(row)
            labels.append(f"{2 ** x[i]:g}->{2 ** x[i + k]:g}")
            if k == 1:
                adjacent.append(row)
    if len(x) >= 2:
        rows.append(-(x - x.mean()) / np.sum((x - x.mean()) ** 2))
        labels.append("full")
    if len(adjacent) >= 2:
        mid = (x[:-1] + x[1:]) / 2
        rows.append(((mid - mid.mean()) / np.sum((mid - mid.mean()) ** 2)) @ np.array(adjacent))
        labels.append("trend")
    return labels, np.array(rows)


def t_interval(v):
    """Mean of per-seed values and its half-width of the t interval over seeds."""
    v = np.asarray(v, float)
    return float(v.mean()), float(student.ppf(1 - LEVEL / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def slope_report(Y, x, draws=2000, seed=0):
    """Per statistic of trajectories Y (seeds x T) over log2 T = x: per-seed values, their mean (= the statistic of the mean
    trajectory), the t CI, and two separate nulls of "eta* the same at every T": the t band and the studentised sign-flip
    band of the centred per-seed values (the paired-mean null, Monte Carlo p = (1 + k) / (1 + draws))."""
    Y = np.asarray(Y, float)
    n = len(Y)
    if n < MIN_SEEDS:
        raise ValueError(f"{n} seeds: paired intervals need at least {MIN_SEEDS}")
    labels, L = contrasts(x)
    V = Y @ L.T
    mean, d = V.mean(0), V - V.mean(0)
    sd = V.std(0, ddof=1)
    flipped = np.random.default_rng(seed).choice([-1.0, 1.0], (draws, n)) @ d / n
    t_null = flipped / np.sqrt(np.maximum(np.sum(d ** 2, axis=0) - n * flipped ** 2, 1e-300) / (n - 1) / n)   # studentised, as t_stat
    flip = np.quantile(t_null, [LEVEL / 2, 1 - LEVEL / 2], axis=0) * sd / np.sqrt(n)
    p_flip = (1 + np.sum(np.abs(t_null) >= np.abs(mean / (sd / np.sqrt(n))), axis=0)) / (1 + draws)
    out = []
    for j, lab in enumerate(labels):
        m, h = t_interval(V[:, j])
        out.append({"label": lab, "value": m, "per_seed": V[:, j].tolist(), "ci_t": [m - h, m + h], "null_t": [-h, h],
                    "null_flip": [float(flip[0, j]), float(flip[1, j])], "p_flip": float(p_flip[j]),
                    "outside_t": bool(abs(m) > h), "outside_flip": bool(m < flip[0, j] or m > flip[1, j])})
    return out


def fits(Y, x, points=101):
    """Per row of Y: OLS power law and the cap y = min(c, a - CAP_SLOPE x), profiled over its break (a changepoint, so not an
    equal-parameter comparison): (gamma, SS_power, SS_cap, log2 break)."""
    Y, xc = np.atleast_2d(Y), x - x.mean()
    resid = Y - Y.mean(1, keepdims=True)
    slope = resid @ xc / np.sum(xc ** 2)
    ss_power = np.sum((resid - slope[:, None] * xc) ** 2, axis=1)
    breaks = np.linspace(x.min(), x.max(), points)
    tail = CAP_SLOPE * np.maximum(x[None] - breaks[:, None], 0)
    Z = Y[:, None, :] + tail[None]                      # y - (c - tail) = Z - c
    ss = np.sum((Z - Z.mean(2, keepdims=True)) ** 2, axis=2)
    k = ss.argmin(1)
    return -slope, ss_power, ss[np.arange(len(Y)), k], breaks[k]


def t_stat_rows(v):
    """Paired t statistic of each row of per-seed values."""
    return v.mean(-1) / (v.std(-1, ddof=1) / np.sqrt(v.shape[-1]))


def bend_report(Y, x, draws=200, seed=0):
    """Cap against power law, fitted per seed and to the mean trajectory. Verdict inputs: the one-sided paired t tests of
    per-seed delta SS = SS_power - SS_cap and per-seed trend (both > 0 under a cap), and a parametric bootstrap of their
    studentised statistics under the power law fitted to the mean trajectory, with the seed covariance estimated from Y and
    re-estimated in every simulated n-seed sample (p = (1 + k) / (1 + draws))."""
    Y, x = np.asarray(Y, float), np.asarray(x, float)
    n = len(Y)
    if n < MIN_SEEDS:
        raise ValueError(f"{n} seeds: paired tests need at least {MIN_SEEDS}")
    trend_row = contrasts(x)[1][-1]
    _, ss_p, ss_c, _ = fits(Y, x)
    dss, trend = ss_p - ss_c, Y @ trend_row
    mean_g, mean_p, mean_c, brk = fits(Y.mean(0), x)
    observed = (t_stat_rows(dss), t_stat_rows(trend))
    centre = Y.mean() - mean_g[0] * (x - x.mean())                      # the power law fitted to the mean trajectory
    factor = (Y - Y.mean(0)) / np.sqrt(n - 1)
    S = centre + (np.random.default_rng(seed).normal(size=(draws, n, n)) @ factor).reshape(draws * n, -1)
    _, a, b, _ = fits(S, x)
    sims = np.stack([t_stat_rows((a - b).reshape(draws, n)), t_stat_rows((S @ trend_row).reshape(draws, n))], axis=1)
    return {"gamma_power": float(mean_g[0]), "delta_ss_mean_trajectory": float(mean_p[0] - mean_c[0]), "break_T": float(2 ** brk[0]),
            "delta_ss_seeds": dss.tolist(), "trend_seeds": trend.tolist(),
            "delta_ss": float(dss.mean()), "trend": float(trend.mean()),
            "p_t_delta_ss": float(student.sf(observed[0], n - 1)), "p_t_trend": float(student.sf(observed[1], n - 1)),
            "p_boot_delta_ss": float((1 + np.sum(sims[:, 0] >= observed[0])) / (1 + draws)),
            "p_boot_trend": float((1 + np.sum(sims[:, 1] >= observed[1])) / (1 + draws))}


def bend_rejects(b):
    """The power law is rejected when all four bend p-values are below LEVEL."""
    return all(b[k] < LEVEL for k in ("p_t_delta_ss", "p_t_trend", "p_boot_delta_ss", "p_boot_trend"))


def mapped_interval(per_seed, mean_value, f):
    """f applied to the mean-trajectory value, and the t interval over the per-seed mapped values (f is monotone, so this is
    the interval of the mapped statistic; nan where any seed leaves f's domain)."""
    m, h = t_interval([f(g) for g in per_seed])
    return f(mean_value), m - h, m + h


MODE_MARGIN = 0.05     # nats above the seed-median for a run to count as slow-mode


def mode_counts(V, margin=MODE_MARGIN):
    """Per grid point (columns of V = seeds x grid) the number of runs more than margin above the seed-median."""
    return (np.asarray(V) - np.median(V, axis=0) > margin).sum(0)


def parabola_optima(grid, M):
    """Vertex of the parabola through the grid best of each row of M (curves over the sorted grid) and its two neighbours
    (reporting.quadratic_optimum's fit, vectorised) and a mask of rows where it is usable: finite points, convex, not a
    grid edge, vertex inside the grid. Unusable rows return the grid best."""
    grid, M = np.asarray(grid, float), np.asarray(M, float)
    best = M.argmin(1)
    start = np.clip(best - 1, 0, len(grid) - 3)
    xs = grid[start[:, None] + np.arange(3)] - grid[start + 1][:, None]
    ys = np.take_along_axis(M, start[:, None] + np.arange(3), 1)
    with np.errstate(all="ignore"):
        a, b, _ = np.linalg.solve(xs[:, :, None] ** np.array([2, 1, 0]), ys[:, :, None])[..., 0].T
        vertex = grid[start + 1] - b / (2 * a)
        ok = np.isfinite(ys).all(1) & (a > 0) & (best > 0) & (best < len(grid) - 1) & (vertex >= grid[0]) & (vertex <= grid[-1])
    return np.where(ok, vertex, grid[best]), ok


def percentile_ci(draws):
    return [float(v) for v in np.nanpercentile(draws, [100 * LEVEL / 2, 100 * (1 - LEVEL / 2)], axis=0)]


def interval_summary(theta, draws, jack):
    """Diagnostics of a statistic with point estimate theta, bootstrap draws and leave-one-seed-out estimates jack: bootstrap
    mean and bias (flagged when |bias| > 1/4 of the percentile width), the percentile, basic (2 theta - q) and jackknife-t
    (n - 1 df) intervals, the delete-one range and the jackknife SE."""
    q = percentile_ci(draws)
    n, jack = len(jack), np.asarray(jack, float)
    se = float(np.sqrt((n - 1) / n * np.sum((jack - jack.mean()) ** 2)))
    h = float(student.ppf(1 - LEVEL / 2, n - 1) * se)
    bias = float(np.mean(draws) - theta)
    return {"boot_mean": float(np.mean(draws)), "bias": bias, "bias_flag": bool(abs(bias) > (q[1] - q[0]) / 4),
            "percentile": q, "basic": [2 * theta - q[1], 2 * theta - q[0]], "jackknife_t": [theta - h, theta + h],
            "jack_range": [float(jack.min()), float(jack.max())], "jack_se": se}


def excludes(interval, value):
    return not interval[0] <= value <= interval[1]


def median_report(curves, x, draws=2000, seed=0):
    """Median-curve optima log2 eta*(T) of curves = [(grid, V)] per T (V = seeds x grid, the same seeds at every T) over
    log2 T = x, with a seed bootstrap (indices resampled jointly across Ts) of every contrast of contrasts(x), and the bend
    test (cap vs power law) on the optima with its null from the power law fitted to them and the bootstrap
    covariance (p = (1 + k) / (1 + draws)). A point or draw whose median-curve optimum is unusable uses the grid best;
    fallback = its fraction per T (point flags it too)."""
    x = np.asarray(x, float)
    n = len(curves[0][1])
    if n < MIN_SEEDS:
        raise ValueError(f"{n} seeds: bootstrap needs at least {MIN_SEEDS}")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (draws, n))
    point, point_ok, boot, boot_ok = [], [], [], []
    for grid, V in curves:
        o, ok = parabola_optima(grid, np.median(V, 0)[None])
        point.append(o[0]), point_ok.append(bool(ok[0]))
        o, ok = parabola_optima(grid, np.median(np.asarray(V)[idx], axis=1))
        boot.append(o), boot_ok.append(ok)
    point, O = np.array(point), np.array(boot).T
    J = np.array([parabola_optima(grid, np.median(np.stack([np.delete(V, i, 0) for i in range(n)]), axis=1))[0]
                  for grid, V in curves]).T                                  # leave-one-seed-out optima, seeds x T
    labels, L = contrasts(x)
    values, G, GJ = L @ point, O @ L.T, J @ L.T
    slopes = []
    for j, lab in enumerate(labels):
        diag = interval_summary(values[j], G[:, j], GJ[:, j])
        uses = [diag[k] for k in DEFAULT_INTERVAL]
        slopes.append({"label": lab, "value": float(values[j]), "ci": diag["percentile"], "draws": G[:, j], **diag,
                       "excludes_0": all(excludes(u, 0.0) for u in uses),
                       "excludes_half": all(excludes(u, CAP_SLOPE) for u in uses)})
    out = {"optima": point.tolist(), "point_fallback": [not k for k in point_ok], "fallback": (1 - np.array(boot_ok).mean(1)).tolist(),
           "slopes": slopes, "modes": [mode_counts(V).tolist() for _, V in curves]}
    if len(x) >= 4:
        trend_row = contrasts(x)[1][-1]
        gamma, ss_p, ss_c, brk = (v[0] for v in fits(point, x))
        observed = (ss_p - ss_c, trend_row @ point)
        S = (point.mean() - gamma * (x - x.mean())) + rng.multivariate_normal(np.zeros(len(x)), np.cov(O.T), draws)
        _, a, b, _ = fits(S, x)
        sims = (a - b, S @ trend_row)
        p = [float((1 + np.sum(s >= o)) / (1 + draws)) for s, o in zip(sims, observed)]
        stat = lambda P: np.stack([(lambda f: f[1] - f[2])(fits(P, x)), P @ trend_row], axis=-1)
        diag = [interval_summary(o, d, j) for o, d, j in zip(observed, stat(O).T, stat(J).T)]
        out["bend"] = {"gamma_power": float(gamma), "break_T": float(2 ** brk), "delta_ss": float(observed[0]), "trend": float(observed[1]),
                       "p_delta_ss": p[0], "p_trend": p[1], "delta_ss_intervals": diag[0], "trend_intervals": diag[1], "rejects": all(v < LEVEL for v in p)}
    return out


def mapped_percentiles(value, draws, f):
    """f at the point value, and the percentile interval of f over bootstrap draws (nan where a draw leaves f's domain)
    with the fraction of draws that did."""
    mapped = np.array([f(g) for g in draws], float)
    return f(value), *percentile_ci(mapped), float(np.isnan(mapped).mean())


def operating_point(curves, window=1.5):
    """Per T of curves = [(grid, V)] (V = seeds x grid) the parameters the simulator needs: basin curvature a (loss ~ a (log2 lr
    - optimum)^2: quadratic fit to the seed-median curve within ``window`` octaves of its best grid point), seed noise sd (MAD sd
    of the residuals about the seed-median, slow runs excluded, rescaled by the median's own variance, ~ (2 - pi/2) / n of a
    run's) and slow-mode rate (fraction of runs more than MODE_MARGIN above the median) and mean excess."""
    out = []
    for grid, V in curves:
        V, grid = np.asarray(V, float), np.asarray(grid, float)
        n, med = len(V), np.median(V, 0)
        near = np.abs(grid - grid[med.argmin()]) <= window
        excess = V - med
        slow = excess > MODE_MARGIN
        mad = np.median(np.abs(excess[~slow] - np.median(excess[~slow])))
        out.append({"curvature": float(np.polyfit(grid[near], med[near], 2)[0]),
                    "sd": float(1.4826 * mad / np.sqrt(1 - (2 - np.pi / 2) / n)),
                    "slow_rate": float(slow.mean()), "slow_size": float(excess[slow].mean()) if slow.any() else 0.0})
    return out


def simulate_sweep(rng, optimum, op, n, points):
    """Curves like the sweep's [(grid, seeds x grid)] for trajectory optimum (log2 lr per T) and per-T parameters op
    (operating_point's keys): a quadratic basin on a half-octave grid of ``points`` centred on the optimum rounded to the half
    octave, Gaussian seed noise, and slow-mode jumps of +slow_size on a contiguous low-lr block of a seed's curve (block length
    uniform in [points / 2, points]; a block hits one seed at one T with probability slow_rate over its mean fraction of the
    grid). Also returns the fraction of runs hit."""
    lengths = np.arange(-(-points // 2), points + 1)
    frac = lengths.mean() / points
    curves, hit = [], 0
    for o, p in zip(optimum, op):
        grid = np.round(o / HALF) * HALF + HALF * np.arange(-(points // 2), points - points // 2)
        V = p["curvature"] * (grid - o) ** 2 + rng.normal(0, p["sd"], (n, points))
        for s in np.flatnonzero(rng.random(n) < p["slow_rate"] / frac):
            k = rng.choice(lengths)
            V[s, :k] += p["slow_size"]
            hit += k
        curves.append((grid, V))
    return curves, hit / (len(op) * n * points)


def trajectories(optima, x):
    """The two true optimum trajectories through the measured optima at log2 T = x: the least-squares power law and the cap
    (flat at C, then slope CAP_SLOPE, break fitted as in fits); with the cap's C and log2 break."""
    x, optima = np.asarray(x, float), np.asarray(optima, float)
    gamma, _, _, brk = (v[0] for v in fits(optima, x))
    tail = CAP_SLOPE * np.maximum(x - brk, 0)
    c = float(np.mean(optima + tail))
    return {"power": optima.mean() - gamma * (x - x.mean()), "cap": c - tail}, {"gamma": float(gamma), "C": c, "T_c": float(2 ** brk)}


def false_alarm_bound(reps):
    """Largest false-alarm rate a test of nominal LEVEL shows at ``reps`` replications with 99% one-sided confidence."""
    return float(binom.ppf(0.99, reps, LEVEL) / reps)


def power_study(op, x, truths, n, points, reps, draws, seed=0):
    """Per model of truths ({name: log2 eta* at x}), over ``reps`` simulated sweeps of n seeds: per contrast the false-alarm rate
    of the verdict (both DEFAULT_INTERVAL intervals exclude the model's own value), the discrimination rate (they exclude the
    other model's value and not its own) and the bend test's rejection rate."""
    labels, L = contrasts(x)
    rng = np.random.default_rng(seed)
    out = {}
    for name, truth in truths.items():
        other = next(k for k in truths if k != name)
        own, rival = L @ truth, L @ truths[other]
        false, found, bend = np.zeros(len(labels)), np.zeros(len(labels)), 0
        for i in range(reps):
            m = median_report(simulate_sweep(rng, truth, op, n, points)[0], x, draws, seed=i)
            verdict = lambda v: np.array([all(excludes(s[k], v[j]) for k in DEFAULT_INTERVAL) for j, s in enumerate(m["slopes"])])
            false += verdict(own)
            found += verdict(rival) & ~verdict(own)
            bend += m["bend"]["rejects"]
        out[name] = {"labels": labels, "false_alarm": false / reps, "discrimination": found / reps, "bend": bend / reps, "other": other}
    return out
