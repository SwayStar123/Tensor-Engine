"""Statistics of per-seed vectors correlated across widths (coupled designs): contrast variances, covariance-aware forms
of gate 1a.1's lack-of-fit F and gate 2.1's drift TOST, their seed counts and simulated rejection rates. Gate 1a.1's
low-side t and gate 2.1's per-seed slope t are linear per seed given the seed-mean weights, so exact at any covariance
to second order in those weights."""

import math

import numpy as np
from scipy import stats
from scipy.optimize import brentq

from experiments import verdicts
from experiments.release import coord, seeds

POWER_REPS = 4000    # `decay_power`'s draws where simulated: Monte Carlo se ≤ 0.004 at coord.POWER = 0.95


def covariance(values):
    """(Σ, its correlation matrix): the across-seed covariance (ddof 1) of ``values`` (seeds × widths)."""
    sigma = np.cov(np.asarray(values, dtype=float), rowvar=False, ddof=1)
    sd = np.sqrt(np.diag(sigma))
    return sigma, sigma / np.outer(sd, sd)


def variances(sigma, columns):
    """cᵀΣc for each contrast column c of ``columns`` (widths × contrasts); a design's variance-reduction factor is the
    independent design's over the coupled one's."""
    columns = np.asarray(columns, dtype=float)
    return np.einsum("ik,ij,jk->k", columns, np.asarray(sigma, dtype=float), columns)


def difference_contrasts(widths):
    """The successive differences e_{i+1} − e_i over ``widths`` widths, as columns (of log RMS: the per-step slopes)."""
    return np.diff(np.eye(widths), axis=0).T


def slope_contrast(ratios):
    """The OLS slope over log ``ratios`` as a column (of log RMS: gate 1a.1's measured slope)."""
    x = np.log(np.asarray(ratios, dtype=float))
    x = x - x.mean()
    return (x / (x @ x))[:, None]


def lack_of_fit_basis(exponents, ratios, mean):
    """Q: an orthonormal basis of the complement of the law's term columns r^x relative to ``mean``
    (`coord.low_side`'s), so Qᵀ(y / mean) is a seed's lack-of-fit residual, n |Qᵀ1|² the F's numerator times its df
    and trace(QᵀΣQ) its expectation under the law."""
    r = np.asarray(ratios, dtype=float)
    terms = np.stack([r ** x for x in exponents], axis=1) / np.asarray(mean, dtype=float)[:, None]
    return np.linalg.qr(terms, mode="complete")[0][:, len(exponents):]


def hotelling(rms, fit, level):
    """``fit``'s lack-of-fit test at any cross-width covariance: Hotelling T² of z = Qᵀ(y / mean)
    (`lack_of_fit_basis`), F = (n − p) T² / (p (n − 1)) ~ F(p, n − p, λ = n μ_zᵀΣ_z⁻¹μ_z) for Gaussian seeds, exact given
    the seed-mean weights (their error enters to second order). A
    remainder |b|² ≤ B bounds the null's λ by n B / λ_min(Σ_z), plugged in at the sample covariance."""
    ys = np.asarray(rms, dtype=float) ** fit["power"]
    n, mean = len(ys), ys.mean(axis=0)
    q = lack_of_fit_basis(fit["exponents"], fit["ratios"], mean)
    p = q.shape[1]
    if n <= p:
        raise ValueError(f"Hotelling T² needs more seeds than lack-of-fit df: {n} seeds, {p} df")
    z = (ys / mean) @ q
    centre = z.mean(axis=0)
    s = np.atleast_2d(np.cov(z, rowvar=False, ddof=1))
    t2 = float(n * centre @ np.linalg.solve(s, centre))
    df = (p, n - p)
    lambda0 = n * fit["remainder"] / float(np.linalg.eigvalsh(s)[0])
    f = (n - p) * t2 / (p * (n - 1))
    threshold = coord.lack_of_fit_threshold(level, df, lambda0)
    return {"T2": t2, "F": f, "F_df": list(df), "lambda0": lambda0, "F_threshold": threshold, "passed": f <= threshold}


def drift_tost(axis, vertices, offsets, tolerance, level=verdicts.LEVEL):
    """Gate 2.1's TOST on the per-seed `verdicts.drift_slope` of ``vertices`` (seeds × widths): a fixed linear
    functional per seed, so its t over the seeds (n − 1 df, `verdicts.interval`) is exact for Gaussian seeds at any
    covariance."""
    slopes = [verdicts.drift_slope(axis, v, offsets) for v in vertices]
    low, high = verdicts.interval(slopes, level)
    return {"slope": float(np.mean(slopes)), "spread": float(np.std(slopes, ddof=1)), "bounds": [low, high],
            "fixed": -tolerance < low and high < tolerance}


def _first(enough, start, cap=math.inf):
    """The n ≥ ``start`` where ``enough`` first holds by doubling then bisection: enough(n) and n == start or not
    enough(n − 1), the smallest such n for a monotone ``enough``; None where it fails at every n ≤ ``cap``."""
    if enough(start):
        return start
    low, high = start, 2 * start
    while not enough(min(high, cap)):
        if high >= cap:
            return None
        low, high = high, 2 * high
    high = min(high, cap)
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (low, mid) if enough(mid) else (mid, high)
    return high


def t_count(a, spread, level):
    """The smallest seed count ≥ 2 at which the low-side t reaches POWER (`seeds.power`), ``spread`` the per-seed sd of
    a under the design."""
    if not (a > 0 and 0 < spread < math.inf):
        raise ValueError(f"no seed count: a {a}, spread {spread}")
    return _first(lambda n: seeds.power(a, spread, n, level) >= coord.POWER, 2)


def naive_decay_count(fit, level):
    """The registered count against n^-DECAY (`seeds.decay_power`, independent widths); None where the decay is lost in
    the law's span or within the stated remainder (no count reaches POWER)."""
    shift = seeds.decay_shift(fit)
    if shift is None or not 0 < shift < math.inf or shift * fit["noise"] <= fit["remainder"]:
        return None
    return _first(lambda n: seeds.decay_power(fit, n, level) >= coord.POWER, 2)


def decay_noncentrality(fit, sigma):
    """(eᵀΣ_z⁻¹e, B / λ_min(Σ_z)): per seed, the Hotelling noncentrality of ``fit``'s pilot law times n^-DECAY (e = Qᵀ1,
    the `seeds.decay_shift` residual, Q at the decayed curve) and its null bound, Σ_z = QᵀΣQ with ``sigma`` the
    relative covariance (multiplicative noise carried over to the decayed row, the approximation)."""
    r = np.asarray(fit["ratios"], dtype=float)
    q = lack_of_fit_basis(fit["exponents"], r, np.asarray(fit["curve"]) * r ** (-coord.DECAY * fit["power"]))
    e = q.sum(axis=0)
    s = q.T @ np.asarray(sigma, dtype=float) @ q
    return float(e @ np.linalg.solve(s, e)), fit["remainder"] / float(np.linalg.eigvalsh(s)[0])


def decay_power(fit, sigma, n, level, reps=POWER_REPS, seed=0):
    """The probability that `hotelling` fails ``fit``'s law times n^-DECAY at ``n`` seeds: noncentral F(p, n − p) at
    remainder 0 (exact); else the rejection rate of `hotelling` itself over ``reps`` draws of RMS^power = the decayed
    curve times (1 + ε), ε ~ N(0, ``sigma``), common random numbers across ``n`` (a plug-in null bound has no closed
    form)."""
    if fit["remainder"] == 0:
        p = len(fit["ratios"]) - len(fit["exponents"])
        df = (p, n - p)
        shift, _ = decay_noncentrality(fit, sigma)
        return float(stats.ncf.sf(coord.lack_of_fit_threshold(level, df, 0.0), *df, n * shift))
    r = np.asarray(fit["ratios"], dtype=float)
    mean = np.asarray(fit["curve"], dtype=float) * r ** (-coord.DECAY * fit["power"])
    u, s, _ = np.linalg.svd(np.asarray(sigma, dtype=float))
    noise = np.random.default_rng(seed).standard_normal((n, reps, len(r))) @ (u * np.sqrt(s)).T
    if (noise <= -1).any():
        raise ValueError("a draw of RMS^power is not positive: multiplicative Gaussian noise does not fit this sigma")
    return sum(not hotelling((mean * (1 + noise[:, k])) ** (1 / fit["power"]), fit, level)["passed"]
               for k in range(reps)) / reps


def decay_count(fit, sigma, level, reps=POWER_REPS, seed=0):
    """The seed count > p at which `decay_power` first reaches POWER (`_first`); None where the decay's noncentrality
    is within the null's bound (none does)."""
    shift, null = decay_noncentrality(fit, sigma)
    if not shift > null:
        return None
    return _first(lambda n: decay_power(fit, sigma, n, level, reps, seed) >= coord.POWER,
                  len(fit["ratios"]) - len(fit["exponents"]) + 1)


def drift_count(tolerance, spread, level):
    """The smallest seed count ≥ 2 at which `drift_tost` reaches verdicts.POWER at true slope 0, ``spread`` the per-seed
    slope's sd (`verdicts.equivalence_power`)."""
    if not (tolerance > 0 and 0 < spread < math.inf):
        raise ValueError(f"no seed count: tolerance {tolerance}, spread {spread}")
    return _first(lambda n: verdicts.equivalence_power(tolerance, spread, n, level) >= verdicts.POWER, 2)


def _rates(hits, reps):
    return {name: (h / reps, math.sqrt(h / reps * (1 - h / reps) / reps)) for name, h in hits.items()}


def lack_of_fit_rates(sigma, mean, e, power, drops, ratios, n, level, reps, rng, remainder):
    """{"naive": `coord.low_side`'s F, "hotelling": `hotelling`}: each test's (rejection rate, Monte Carlo se) over
    ``reps`` draws of ``n`` seeds of RMS^power = ``mean`` (1 + ε), ε ~ N(0, ``sigma``), fitted with the stated
    ``remainder``: the level on the law or at the remainder's bound, the power off it."""
    mean = np.asarray(mean, dtype=float)
    hits = {"naive": 0, "hotelling": 0}
    for _ in range(reps):
        rms = (mean * (1 + rng.multivariate_normal(np.zeros(len(mean)), sigma, size=n))) ** (1 / power)
        fit = coord.low_side(e, power, drops, ratios, rms, remainder)
        hits["naive"] += fit["F"] > coord.lack_of_fit_threshold(level, fit["F_df"], fit["lambda0"])
        hits["hotelling"] += not hotelling(rms, fit, level)["passed"]
    return _rates(hits, reps)


def drift_rates(sigma, axis, offsets, slope, tolerance, n, level, reps, rng):
    """{"naive": `verdicts.drift_bounds` on the seed-mean optima, "per_seed": `drift_tost`}: each test's (rate of
    declaring the optimum fixed, Monte Carlo se) over ``reps`` draws of ``n`` seeds' vertices ``slope`` x + ε,
    ε ~ N(0, ``sigma``): the level at slope ±``tolerance``."""
    axis = np.asarray(axis, dtype=float)
    hits = {"naive": 0, "per_seed": 0}
    for _ in range(reps):
        vertices = slope * axis + rng.multivariate_normal(np.zeros(len(axis)), sigma, size=n)
        low, high = verdicts.drift_bounds(axis, vertices.mean(axis=0), offsets, level)
        hits["naive"] += -tolerance < low and high < tolerance
        hits["per_seed"] += drift_tost(axis, vertices, offsets, tolerance, level)["fixed"]
    return _rates(hits, reps)


def nested_prediction(variances, widths):
    """The exact-empirical-mean nested model's covariance from the independent design's per-width ``variances``:
    √(v_j v_l) √(n_min / n_max), i.e. s² / max(n_j, n_l) at v_j = s² / n_j (P28 eq. 12–13). A reference model to
    compare measured contrasts against, not a derivation for trained observables (P28 Thm 6: it can fail)."""
    v = np.asarray(variances, dtype=float)
    n = np.asarray(widths, dtype=float)
    return np.sqrt(np.outer(v, v) * np.minimum.outer(n, n) / np.maximum.outer(n, n))


def control_adjust(values, controls, pilot):
    """(Z, B): Z = Y − β_j·C_j per coordinate j on the seeds after the first ``pilot`` (P28 Thm 9), ``controls``
    (seeds × k × r) with mean exactly 0, β_j the least-squares fit of the pilot's centred Y_j on its uncentred controls
    (their mean is known). Given the pilot, the rows of Z are iid with Y's mean and covariance (22)."""
    y = np.asarray(values, dtype=float)
    c = np.asarray(controls, dtype=float)
    if not c.shape[2] < pilot < len(y):
        raise ValueError(f"a pilot of {pilot} seeds cannot fit {c.shape[2]} controls and leave evaluation seeds")
    centred = y[:pilot] - y[:pilot].mean(axis=0)
    b = np.stack([np.linalg.lstsq(c[:pilot, j], centred[:, j], rcond=None)[0] for j in range(y.shape[1])])
    return y[pilot:] - np.einsum("sjr,jr->sj", c[pilot:], b), b


SCAN = 256    # `ratio_free`'s brackets over arctan τ: a projection component narrower than π / SCAN can be missed


def ratio_free(D, K, z, tolerance, level=verdicts.LEVEL):
    """Gate 2.1 from per-seed D_sj, K_sj (P28 eq. 55) without dividing by curvature: the τ-projection of P28 Thm 21's
    Hotelling set of (t0, τ), R_sj = D_sj + (t0 + τ z_j) K_sj (eq. 64), as intervals (±inf where unbounded); "fixed"
    iff it is non-empty and inside (−tolerance, tolerance) (level ≤ α); "common_rejected": eq. (65)'s test of τ = 0.
    At each τ the maximum over t0 (∞ included) is exact (roots of a trigonometric polynomial in arctan t0); endpoints
    by brentq between sign changes on SCAN points of arctan τ, so an accepted interval narrower than a grid cell can be
    missed, which errs toward declaring fixed."""
    D, K = np.asarray(D, dtype=float), np.asarray(K, dtype=float)
    n, m = D.shape
    if n <= m:
        raise ValueError(f"Hotelling T² needs more seeds than widths: {n} seeds, {m} widths")
    zc = np.asarray(z, dtype=float) - np.mean(z)    # t0 + τ z = (t0 + τ z̄) + τ (z − z̄): the τ-projection is unchanged
    width_scale = 1 / np.sqrt((D**2 + K**2).mean(axis=0))    # T² is invariant under per-width scaling of R
    blocks = [D * width_scale, K * zc * width_scale, K * width_scale]
    rms = [math.sqrt((b**2).mean()) for b in blocks]
    if not min(rms) > 0:
        raise ValueError("D, K and z must vary: the set is not identified")
    x = np.hstack([b / r for b, r in zip(blocks, rms)])
    mean = x.mean(axis=0)    # Gram blocks as (block pair, m·m), so a weight pair's Gram is one matmul
    gram, centred = ((g.reshape(3, m, 3, m).transpose(0, 2, 1, 3).reshape(9, m * m))
                     for g in (x.T @ x / n, x.T @ x / n - np.outer(mean, mean)))
    c_alpha = m * (n - 1) / (n - m) * float(stats.f.isf(level, m, n - m))
    keep = (n - 1) / (n - 1 + c_alpha)    # 1 − g at T² = c_α
    order = 2 * m + 1    # samples fixing a degree-m trigonometric polynomial in ψ = 2φ
    freq = np.fft.fftfreq(order, 1 / order)

    def margin(theta):
        """max over t0 of det(RᵀCR) − keep·det(RᵀR), over the mean of det(RᵀR) (> 0, so continuous in θ)."""
        theta = np.atleast_1d(theta)
        psi = 2 * np.pi * np.arange(order) / order

        def dets(phi):
            w = np.stack([np.cos(theta)[:, None] * np.cos(phi), np.sin(theta)[:, None] * np.cos(phi),
                          np.broadcast_to(np.sin(phi), (len(theta), phi.shape[-1]))], axis=-1)
            pairs = (w[..., :, None] * w[..., None, :]).reshape(*w.shape[:-1], 9)
            return [np.linalg.det((pairs @ g).reshape(*w.shape[:-1], m, m)) for g in (centred, gram)]

        inner, outer = dets(np.broadcast_to(psi / 2, (len(theta), order)))
        coef = np.fft.fft(inner - keep * outer, axis=1) / order
        slope = np.zeros((len(theta), 2 * m + 1), dtype=complex)    # u^m dP/dψ / i = Σ_k k c_k u^(k+m)
        slope[:, (freq + m).astype(int)] = freq * coef
        lead = slope[:, -1]
        tiny = 1e-15 * np.abs(slope).max(axis=1)
        lead = np.where(np.abs(lead) > tiny, lead, tiny + (tiny == 0))    # a vanishing c_m: one spurious root pair
        companion = np.zeros((len(theta), 2 * m, 2 * m), dtype=complex)
        companion[:, 1:, :-1] = np.eye(2 * m - 1)
        companion[:, :, -1] = -slope[:, :-1] / lead[:, None]
        critical = np.concatenate([np.angle(np.linalg.eigvals(companion)), np.broadcast_to(psi, (len(theta), order))],
                                  axis=1)
        scale = outer.mean(axis=1)
        inner, outer = dets(critical / 2)
        return (inner - keep * outer).max(axis=1) / scale

    def kept(columns):    # 1 − g of R = ``columns``
        centred_columns = columns - columns.mean(axis=0)
        return np.linalg.det(centred_columns.T @ centred_columns) / np.linalg.det(columns.T @ columns)

    # τ → ±∞ with t0 + τ z_j bounded: column j is free to be orthogonal to 1, the others tend to K's (scale-invariant)
    infinite = max(kept(np.delete(K, j, axis=1)) for j in range(m)) - keep

    def signed(theta):
        theta = np.atleast_1d(theta)
        inside = np.abs(theta) < math.pi / 2
        out = np.full(len(theta), infinite)
        out[inside] = margin(theta[inside])
        return out

    def tau(theta):
        return math.tan(theta) * rms[0] / rms[1] if abs(theta) < math.pi / 2 else math.copysign(math.inf, theta)

    edge = math.atan(tolerance * rms[1] / rms[0])
    grid = np.unique(np.concatenate([np.linspace(-math.pi / 2, math.pi / 2, SCAN + 1), [-edge, 0.0, edge]]))
    accepted = signed(grid) >= 0

    def boundary(i):
        return brentq(lambda t: signed(t)[0], grid[i], grid[i + 1], xtol=1e-12)

    projection, start = [], tau(grid[0]) if accepted[0] else None
    for i in range(len(grid) - 1):
        if accepted[i] != accepted[i + 1]:
            point = tau(boundary(i))
            if accepted[i]:
                projection.append([start, point])
            else:
                start = point
    if accepted[-1]:
        projection.append([start, math.inf])
    fixed = bool(projection) and all(-tolerance < low and high < tolerance for low, high in projection)
    return {"projection": projection, "fixed": fixed, "common_rejected": bool(margin(0.0)[0] < 0),
            "T2_threshold": c_alpha, "df": [m, n - m]}


def derivative_drift(D, K, z, tolerance, level=verdicts.LEVEL):
    """Gate 2.1's TOST on U_s = −Σ_j w_j D_sj / κ_j (P28 eq. 66), w the OLS slope weights over ``z`` (Σw = 0, Σwz = 1)
    and κ_j the seed-mean K_j plugged in: U is a fixed linear functional, so exact (`verdicts.interval`, n − 1 df), only
    given κ, and E U = τ only at κ̂ = κ. ``variance`` is v_τ; the seed count is `drift_count` at its square root, the
    exact-t form of N ≥ v_τ (z_{1−α} + z_{1−β/2})² / τ², adapted from (67) to TOST at a true slope 0."""
    D, K = np.asarray(D, dtype=float), np.asarray(K, dtype=float)
    kappa = K.mean(axis=0)
    if not (kappa > 0).all():
        raise ValueError(f"a seed-mean curvature is not positive: {kappa}")
    zc = np.asarray(z, dtype=float) - np.mean(z)
    u = -D @ (zc / (zc @ zc) / kappa)
    low, high = verdicts.interval(u, level)
    return {"slope": float(u.mean()), "variance": float(u.var(ddof=1)), "bounds": [low, high],
            "fixed": -tolerance < low and high < tolerance}


def _dk_draws(mean_D, mean_K, cov, z, slope, n, reps, rng):
    """``reps`` × ``n`` Gaussian seed vectors (D, K) with covariance ``cov`` (D's widths, then K's), mean K ``mean_K``
    and mean D −(t0 + slope (z − z̄)) mean_K, t0 the common optimum −``mean_D`` / ``mean_K`` at slope 0."""
    mean_D, mean_K = np.asarray(mean_D, dtype=float), np.asarray(mean_K, dtype=float)
    t0 = -mean_D / mean_K
    if not np.allclose(t0, t0[0]):
        raise ValueError(f"mean_D / mean_K must give one optimum at slope 0, not {t0}")
    zc = np.asarray(z, dtype=float) - np.mean(z)
    return rng.multivariate_normal(np.concatenate([-(t0 + slope * zc) * mean_K, mean_K]), cov, size=(reps, n))


def _ratio_free_hits(draws, z, tolerance, level):
    m = draws.shape[2] // 2
    return sum(ratio_free(draw[:, :m], draw[:, m:], z, tolerance, level)["fixed"] for draw in draws)


def ratio_free_rates(mean_D, mean_K, cov, z, slope, tolerance, n, level, reps, rng):
    """{"ratio_free": `ratio_free`, "derivative": `derivative_drift`, "derivative_undefined"}: (rate, Monte Carlo se)
    of declaring fixed over the same ``reps`` draws of `_dk_draws`, each test on its own: a draw whose seed-mean
    curvature is not positive has no derivative test (not fixed, counted in "derivative_undefined")."""
    draws = _dk_draws(mean_D, mean_K, cov, z, slope, n, reps, rng)
    m = len(mean_K)
    hits = {"ratio_free": _ratio_free_hits(draws, z, tolerance, level), "derivative": 0, "derivative_undefined": 0}
    for draw in draws:
        if (draw[:, m:].mean(axis=0) > 0).all():
            hits["derivative"] += derivative_drift(draw[:, :m], draw[:, m:], z, tolerance, level)["fixed"]
        else:
            hits["derivative_undefined"] += 1
    return _rates(hits, reps)


def ratio_free_count(mean_D, mean_K, cov, z, tolerance, level, reps, cap, seed=0):
    """The seed count in (m, ``cap``] at which `ratio_free` declares slope 0 fixed at rate ≥ verdicts.POWER over ``reps``
    draws (`_dk_draws`, the same random numbers at every count; monotone only up to Monte Carlo), None above ``cap``."""
    def enough(n):
        draws = _dk_draws(mean_D, mean_K, cov, z, 0.0, n, reps, np.random.default_rng(seed))
        return _ratio_free_hits(draws, z, tolerance, level) / reps >= verdicts.POWER
    return _first(enough, len(mean_K) + 1, cap)
