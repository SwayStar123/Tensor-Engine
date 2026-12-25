"""F200-C07 check: the eps-dominated branch of a floored divisor y = g * x / d(m), m = mean(x^2).

Rows (REPORT.md): with kappa = dlog d / dlog sqrt(m) in [0, kappa_max] and d in [d_lo, d_hi] on m <= eps,
every singular value of dy/dx lies in [g (1 - kappa_max) / d_hi, g / d_lo]; forward, change, backward and gain
gradient follow. A row is refused where m > eps (the bracket is no longer constant). The crossover along an axis
sits where m0 r^order = eps. Run: python fleet/C07/check_eps_dominated.py (numpy only)."""
import numpy as np

rng = np.random.default_rng(0)


class Refused(Exception):
    pass


# floor kinds: d(m), and on m <= eps the brackets (d_lo, d_hi, kappa_max) in units of the floor f
FLOORS = {
    "add (m+eps)^1/2": (lambda m, eps: np.sqrt(m + eps), lambda eps: (np.sqrt(eps), np.sqrt(2 * eps), 0.5)),
    "clamp max(m^1/2, eps^1/2)": (lambda m, eps: np.maximum(np.sqrt(m), np.sqrt(eps)),
                                  lambda eps: (np.sqrt(eps), np.sqrt(eps), 0.0)),
    "outer m^1/2 + eps^1/2": (lambda m, eps: np.sqrt(m) + np.sqrt(eps),
                              lambda eps: (np.sqrt(eps), 2 * np.sqrt(eps), 0.5)),
}


def rows(m, eps, kind):
    """The eps-dominated rows' two-sided gain bracket (lo, hi) for |dy| / |g dx| (and its transpose); refuses m > eps."""
    if not np.all(m <= eps):
        raise Refused(f"m = {np.max(m):.3g} > eps = {eps:.3g}: the eps-dominated rows do not apply")
    d_lo, d_hi, kappa = FLOORS[kind][1](eps)
    return (1 - kappa) / d_hi, 1 / d_lo


def forward(x, g, eps, kind):
    return g * x / FLOORS[kind][0](np.mean(x * x), eps)


def jacobian(x, g, eps, kind, h=1e-6):
    n = x.size
    scale = h * np.sqrt(np.mean(x * x))
    cols = [(forward(x + scale * e, g, eps, kind) - forward(x - scale * e, g, eps, kind)) / (2 * scale)
            for e in np.eye(n)]
    return np.stack(cols, axis=1)


def check_rows(n=24, eps=1e-5, trials=40):
    worst = {}
    for kind in FLOORS:
        slack = 1.0
        for _ in range(trials):
            m = eps * 10 ** rng.uniform(-6, 0)                      # anywhere at or below the floor
            x = rng.standard_normal(n)
            x *= np.sqrt(m / np.mean(x * x)) * (1 - 1e-9)
            g = np.exp(rng.standard_normal())                       # a uniform gain (the init case the claim reads)
            lo, hi = rows(np.mean(x * x), eps, kind)
            # forward: rms(y) in [g rms(x) / d_hi, g rms(x) / d_lo]
            d_lo, d_hi, _ = FLOORS[kind][1](eps)
            ratio = np.sqrt(np.mean(forward(x, g, eps, kind) ** 2) / np.mean(x * x)) / g
            assert 1 / d_hi * (1 - 1e-9) <= ratio <= 1 / d_lo * (1 + 1e-9), (kind, "forward")
            # change and backward: every singular value of J (so of J^T) in g [lo, hi]
            s = np.linalg.svd(jacobian(x, g, eps, kind), compute_uv=False) / g
            assert lo * (1 - 1e-5) <= s.min() and s.max() <= hi * (1 + 1e-5), (kind, "jacobian", s.min(), s.max())
            slack = min(slack, s.min() / lo, hi / s.max())
            # finite change with the segment inside the ball m <= eps: same bracket (J symmetric positive definite)
            x2 = rng.standard_normal(n)
            x2 *= np.sqrt(eps * rng.uniform(0, 1) / np.mean(x2 * x2)) * (1 - 1e-9)
            dy = forward(x2, g, eps, kind) - forward(x, g, eps, kind)
            r = np.linalg.norm(dy) / np.linalg.norm(x2 - x) / g
            assert lo * (1 - 1e-9) <= r <= hi * (1 + 1e-9), (kind, "finite change", r, lo, hi)
            # gain gradient, entrywise: dL/dg_i = (dL/dy_i) x_i / d, |.| in |dL/dy_i| |x_i| [1/d_hi, 1/d_lo]
            gy = rng.standard_normal(n)
            gvec = np.full(n, g)
            num = np.array([(np.dot(gy, (gvec + 1e-6 * e) * x) - np.dot(gy, (gvec - 1e-6 * e) * x)) / 2e-6
                            for e in np.eye(n)]) / FLOORS[kind][0](np.mean(x * x), eps)
            q = np.abs(num) / (np.abs(gy) * np.abs(x))
            assert np.all((1 / d_hi) * (1 - 1e-6) <= q) and np.all(q <= (1 / d_lo) * (1 + 1e-6)), (kind, "gain")
            # scale share: x . dy/dx = rho y with rho = 1 - kappa >= 1/2 (no scale symmetry on this branch)
            t = 1e-6
            share = (forward((1 + t) * x, g, eps, kind) - forward((1 - t) * x, g, eps, kind)) / (2 * t)
            rho = np.dot(share, forward(x, g, eps, kind)) / np.dot(forward(x, g, eps, kind), forward(x, g, eps, kind))
            assert 0.5 - 1e-6 <= rho <= 1 + 1e-6, (kind, "rho", rho)
        worst[kind] = slack
    return worst


def negative_control(n=24, eps=1e-5):
    """Above the floor the rows must be refused, and the refusal is needed: the bracket is violated there."""
    x = rng.standard_normal(n)
    x *= np.sqrt(1e4 * eps / np.mean(x * x))
    violated = {}
    for kind in FLOORS:
        try:
            rows(np.mean(x * x), eps, kind)
        except Refused:
            pass
        else:
            raise AssertionError(f"{kind}: rows accepted m = 1e4 eps")
        d_lo, d_hi, kappa = FLOORS[kind][1](eps)
        s = np.linalg.svd(jacobian(x, 1.0, eps, kind), compute_uv=False)
        assert s.min() < 0.1 * (1 - kappa) / d_hi, (kind, "the control does not violate the bracket")
        violated[kind] = s.min() / ((1 - kappa) / d_hi)
    return violated


def locate(order, eps, m0_lo=None, m0_hi=None):
    """The band of ratios r (to the base build) containing the crossover m0 r^order = eps, from a two-sided base
    moment m0 in [m0_lo, m0_hi]: (certainly base-branch up to, certainly far-branch from). Refuses an order of 0
    (no crossover: the branches share the exponent) and a base moment with no bound on a side (that end is open)."""
    if order == 0:
        raise Refused("the moment does not move along the axis: no crossover")
    if m0_lo is None or m0_hi is None or not 0 < m0_lo <= m0_hi:
        raise Refused("the base moment has no two-sided bound: the band's open end is not located")
    ends = sorted(((eps / m0_lo) ** (1 / order), (eps / m0_hi) ** (1 / order)))
    return ends[0], ends[1]


def check_depth_location(n=256, eps=1e-5, base_depth=4):
    """A stream read that falls along depth: the uniform mean of k = L + 1 independent sources of moment s2 (a model
    of a depth mix at init; moment s2 / k exactly in expectation, order -1). Measured crossover against `locate`, and
    the forward envelope g min(1, sqrt(m / eps)) within [1/sqrt 2, 1] on both sides of it."""
    s2 = 3e-3
    def read(depth, seed):
        r = np.random.default_rng(seed)
        return r.standard_normal((depth + 1, n)).mean(0) * np.sqrt(s2)
    m0 = s2 / (base_depth + 1)                                       # exact expected base moment
    lo, hi = locate(-1, eps, m0, m0)
    predicted = lo
    ratios = np.array([2.0 ** k for k in range(0, 12)])
    moments, outs = [], []
    for r in ratios:
        k = int(round((base_depth + 1) * r))                         # the source count is the moving size
        ms = [np.mean(read(k - 1, seed) ** 2) for seed in range(3)]
        ys = [np.sqrt(np.mean(forward(read(k - 1, seed), 1.0, eps, "add (m+eps)^1/2") ** 2)) for seed in range(3)]
        moments.append(np.mean(ms))
        outs.append(np.mean(ys))
    moments, outs = np.array(moments), np.array(outs)
    slope = np.polyfit(np.log(ratios), np.log(moments), 1)[0]
    measured = np.exp(np.interp(0.0, -np.log(moments / eps), np.log(ratios)))    # where the measured moment meets eps
    envelope = np.minimum(1.0, np.sqrt(moments / eps))
    q = outs / envelope
    assert abs(slope + 1) < 0.05, slope
    assert abs(np.log(measured / predicted)) < 0.15, (measured, predicted)
    assert np.all(q > 1 / np.sqrt(2) - 0.02) and np.all(q < 1 + 0.02), q
    far = ratios > 4 * predicted                                     # eps-dominated: output slope = order / 2
    out_slope = np.polyfit(np.log(ratios[far]), np.log(outs[far]), 1)[0]
    assert abs(out_slope + 0.5) < 0.07, out_slope
    for bad in (dict(order=0, eps=eps, m0_lo=m0, m0_hi=m0), dict(order=-1, eps=eps, m0_lo=None, m0_hi=m0)):
        try:
            locate(**bad)
        except Refused:
            continue
        raise AssertionError(f"locate accepted {bad}")
    band = locate(-2, eps, m0 / 4, 4 * m0)
    return dict(moment_slope=slope, predicted=predicted, measured=measured, far_output_slope=out_slope,
                envelope_ratio=(q.min(), q.max()), band_for_4x_uncertain_base_order_minus_2=band)


if __name__ == "__main__":
    print("rows hold on m <= eps; tightest slack (1 = bound attained):", check_rows())
    print("negative control (m = 1e4 eps): refused; min singular value / lower bound:", negative_control())
    print("depth location:", check_depth_location())
    print("ALL CHECKS PASSED")
