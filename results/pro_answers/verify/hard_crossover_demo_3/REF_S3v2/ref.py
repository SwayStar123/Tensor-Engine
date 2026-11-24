"""Independent reimplementation of S3v2's class-location statistic; size under null shapes incl. beyond-cubic."""
import sys, json, math
import numpy as np
from scipy import stats
REPS = 3000
X = np.arange(4.0); A = (X - X.mean()) / ((X - X.mean())**2).sum()
U = np.arange(-2.0, 3.0)
TAU, ALPHA, C = 1 / 12, 0.05, 3

def stat(y, d):
    """y: reps x n x 4 widths x 5 points. Returns located, trend, within, theta, edge (any width fit min outside range)."""
    reps, n = y.shape[:2]
    u = d * U
    V = np.stack([np.ones(5), u, u**2, u**3], 1)
    P = np.linalg.solve(V.T @ V, V.T)              # 4x5 LS
    beta = np.einsum('ij,rnkj->rnki', P, y)
    bm = beta.mean(1)
    _, b1, b2, b3 = np.moveaxis(bm, -1, 0)
    # stationary points of b1 + 2 b2 c + 3 b3 c^2 = 0; minimum has p'' = 2b2 + 6 b3 c > 0
    disc = b2**2 - 3 * b1 * b3
    sq = np.sqrt(np.clip(disc, 0, None))
    with np.errstate(divide='ignore', invalid='ignore'):
        cq = np.where(np.abs(b3) > 1e-12, (-b2 + sq) / (3 * b3), -b1 / (2 * b2))
    cmin = np.where((disc > 0) & (2 * b2 + 6 * b3 * cq > 0), cq, np.nan)
    pdd = 2 * b2 + 6 * b3 * cmin
    # delta method: dc = -(db1 + 2c db2 + 3c^2 db3)/p''
    dev = beta - bm[:, None]
    infl = -(dev[..., 1] + 2 * cmin[:, None] * dev[..., 2] + 3 * cmin[:, None]**2 * dev[..., 3]) / pdd[:, None]
    curvdev = 2 * dev[..., 2] + 6 * cmin[:, None] * dev[..., 3]
    with np.errstate(invalid='ignore'):
        curv_t = pdd / (curvdev.std(1, ddof=1) / math.sqrt(n))
        inside = np.isfinite(cmin) & (np.abs(cmin) <= 2 * d)
        located = (inside & (curv_t > stats.t.isf(0.01, n - 1))).all(1)
    edge = (~inside).any(1)
    theta = np.where(located, cmin @ A, np.nan)
    se = (infl @ A).std(1, ddof=1) / math.sqrt(n)
    with np.errstate(invalid='ignore'):
        trend = located & (np.abs(theta) / se > stats.t.isf(ALPHA / C / 2, n - 1))
        tq = stats.t.isf(ALPHA, n - 1)
        within = located & (theta - tq * se > -TAU) & (theta + tq * se < TAU)
    return dict(located=located.mean(), trend=trend.mean(), within=within.mean(),
                shift=float(np.nanmedian(theta)), sd=float(np.nanstd(theta)), edge=edge.mean())

def run(tag, rng, n, r, d, shape):
    """shape(k, t) -> mean loss at width k, t = log2 class-lr offset from the transferred centre."""
    t = d * U
    mu = np.array([[shape(k, ti) for ti in t] for k in range(4)])
    y = mu[None, None] + r * rng.standard_normal((REPS, n, 4, 5))
    out = stat(y, d)
    # true optimum per width (grid search) for the record
    g = np.linspace(-3 * d, 3 * d, 6001)
    true = [g[np.argmin([shape(k, gi) for gi in g])] for k in range(4)]
    out.update(tag=tag, n=n, r=r, d=d, true_slope=float(np.array(true) @ A))
    print(json.dumps(out)); sys.stdout.flush()
    return out

if __name__ == '__main__':
    rng = np.random.default_rng(424242)
    K = 4.0
    cub = [0.8, 0.0, -0.8, 0.4]
    for n in (16, 40):
        run(f'(i) registered cubic', rng, n, 0.3, 1.0, lambda k, t: 0.5 * K * t**2 + cub[k] * t**3)
    for e in (0.5, 1.0):
        run(f'(ii) curv x2^-.15x offset {e}', rng, 16, 0.1, 1.0,
            lambda k, t, e=e: 0.5 * K * 0.3 * 2**(-0.15 * k) * (t - e)**2)
    # (iii) beyond cubic, true optimum fixed at 0 at every width
    s = 0.3; kc = K * s
    for g in (0.5, -0.5):
        for q0 in (0.05, 0.1):
            qk = lambda k, g=g, q0=q0: q0 * 2**(g * k)
            run(f'(iii) one-sided quartic q0={q0} x2^({g}x)', rng, 16, 0.1, 1.0,
                lambda k, t, qk=qk: 0.5 * kc * t**2 + qk(k) * np.maximum(t, 0)**4)
    lam, t0 = 2.0, 2.0
    for g in (0.5, -0.5, 1.0):
        for w0 in (0.5, 1.0):
            wk = lambda k, g=g, w0=w0: w0 * 2**(g * k)
            # wall w*exp(lam (t - t0)); shift quadratic centre so true min is 0: kc*m = w lam e^{-lam t0}
            run(f'(iii) exp wall w0={w0} x2^({g}x) lam={lam} t0={t0}', rng, 16, 0.1, 1.0,
                lambda k, t, wk=wk: 0.5 * kc * (t - wk(k) * lam * math.exp(-lam * t0) / kc)**2
                + wk(k) * math.exp(lam * (t - t0)))
    # low-side plateau (lr -> 0 freezes the class): logistic-in-t floor, strength changing with width, min at 0
    for g in (0.5, -0.5):
        run(f'(iii) low-side plateau x2^({g}x)', rng, 16, 0.1, 1.0,
            lambda k, t, g=g: 0.5 * kc * t**2 - (0.5 * kc * t**2 - 1.0) * (t < -1) * (1 - 2**(g * k) * 0.0) if False
            else 0.5 * kc * t**2 * (1 / (1 + np.exp(-(t + 1.0) * 2**(g * k) * 2))) * 2 / (1 + 1 / (1 + math.exp(-2 * 2**(g * k)))) )
    # power cell: r .1 n 16 s .05 d 1 loc 1/4
    run('power r.1 n16 s.05 d1 loc1/4', rng, 16, 0.1, 1.0, lambda k, t: 0.5 * K * 0.05 * (t + 0.25 * k)**2)
    # null at low share: how often a width's fit minimum is outside the scan (would trigger extension / beyond range)
    for s_, r_ in ((0.02, 0.1), (0.05, 0.3), (0.02, 0.3)):
        run(f'edge-null s={s_} r={r_}', rng, 16, r_, 1.0, lambda k, t, s_=s_: 0.5 * K * s_ * t**2)
