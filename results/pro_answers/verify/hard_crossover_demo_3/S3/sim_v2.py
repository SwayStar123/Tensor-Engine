"""v2: the class LOCATION statistic (5-point symmetric scan, cubic fit per width), its size under the referee's two
counterexamples, and its power under the corrected formulas.  Seeded numpy, 4000 replications per cell.

Units as sim.py: octaves; loss in units of kappa h^2 (h = 1/2, kappa = 1'H1 = 4); r = sigma/(kappa h^2); class
curvature share s = H_cc/kappa (NOT w_c = (H1)_c/kappa).  Class model per width k (x = 0..3):
  L_k(c) = 1/2 kap_k (c - c*_k)^2 + gam_k (c - c*_k)^3 + r eps,   c*_k = e - loc x,   loc = (H delta)_c/H_cc.
"""
import json, math, sys
import numpy as np
from scipy import stats

H, KAPPA, REPS = 0.5, 4.0, 4000
X = np.arange(4.0)
A = (X - X.mean()) / ((X - X.mean()) ** 2).sum()
TAU = H / 6
ALPHA, C = 0.05, 3            # C scanned classes: the trend test is two-sided at ALPHA / C
GUARD = 0.01                  # per-width one-sided level at which the fitted curvature must be shown positive
OUT = open(sys.argv[1], "w") if len(sys.argv) > 1 else None
U = np.arange(-2.0, 3.0)


def emit(**row):
    if OUT:
        OUT.write(json.dumps(row) + "\n")
        OUT.flush()


def losses(rng, reps, n, r, d, kap, gam, cstar, nu=0.0):
    """reps x seeds x widths x 5 losses at class multipliers d * U."""
    xi = nu * rng.standard_normal((reps, n, 4, 1))
    t = d * U - (np.asarray(cstar)[None, None, :, None] + xi)
    kap, gam = (np.broadcast_to(v, (4,))[None, None, :, None] for v in (kap, gam))
    return 0.5 * kap * t**2 + gam * t**3 + r * rng.standard_normal((reps, n, 4, 5))


def pinv(d):
    u = d * U
    return np.linalg.pinv(np.stack([np.ones(5), u, u**2, u**3], 1))


def location(y, d, alpha=ALPHA, trend_alpha=ALPHA / C, tau=TAU):
    """The registered statistic: per width the interior minimum of the cubic through the seed-mean scan; theta = its OLS
    width slope; delta-method t from per-seed scores.  Returns dict of boolean arrays over reps and the estimate."""
    n = y.shape[1]
    beta = y @ pinv(d).T                                    # reps, seeds, widths, 4
    bm = beta.mean(1)
    b1, b2, b3 = bm[..., 1], bm[..., 2], bm[..., 3]
    disc = b2**2 - 3 * b1 * b3
    root = np.sqrt(np.where(disc > 0, disc, np.nan))
    c = -b1 / (b2 + root)
    curv = 2 * root                                         # p''(c) at the minimum
    dev = beta - bm[:, None]
    score = -(dev[..., 1] + 2 * c[:, None] * dev[..., 2] + 3 * c[:, None] ** 2 * dev[..., 3]) / curv[:, None]
    cscore = 2 * dev[..., 2] + 6 * c[:, None] * dev[..., 3]            # per-seed curvature at c (c's own noise ignored)
    cse = cscore.std(1, ddof=1) / math.sqrt(n)
    with np.errstate(invalid="ignore"):
        located = (np.isfinite(c) & (np.abs(c) <= 2 * d) & (curv / cse > stats.t.isf(GUARD, n - 1))).all(1)
    theta = np.where(located, c @ A, np.nan)
    se = (score @ A).std(1, ddof=1) / math.sqrt(n)
    with np.errstate(invalid="ignore"):
        trend = located & (np.abs(theta) / se > stats.t.isf(trend_alpha / 2, n - 1))
        t = stats.t.isf(alpha, n - 1)
        within = located & (theta - t * se > -tau) & (theta + t * se < tau)
    return dict(located=located, trend=trend, within=within, theta=theta, se=se)


def old_trend(y, d, trend_alpha=ALPHA):
    """v1's statistic on the same runs' +-d points: OLS width slope of g = (L+ - L-)/2d, two-sided t."""
    g = (y[..., 3] - y[..., 1]) / (2 * d)
    k = (y[..., 3] + y[..., 1] - 2 * y[..., 2]) / d**2
    b = g @ A
    n = b.shape[1]
    rej = np.abs(b.mean(1)) / (b.std(1, ddof=1) / math.sqrt(n)) > stats.t.isf(trend_alpha / 2, n - 1)
    return rej, b.mean(1) / k.mean((1, 2))


def se_closed(n, r, d, kap, gam, cstar):
    """Delta-method se of theta: per width Var c* = v' Cov(beta) v / p''^2, v = (0, 1, 2c, 3c^2) at the true minimum."""
    P = pinv(d)
    cov = r**2 * P @ P.T
    kap, gam = np.broadcast_to(kap, (4,)), np.broadcast_to(gam, (4,))
    var = []
    for k in range(4):
        c = cstar[k]
        v = np.array([0.0, 1.0, 2 * c, 3 * c**2])
        var.append(v @ cov @ v / kap[k] ** 2)
    return math.sqrt((A**2 * np.array(var)).sum() / n)


def power_closed(n, se, loc, alpha_two):
    nc = loc / se
    tc = stats.t.isf(alpha_two / 2, n - 1)
    p = stats.nct.sf(tc, n - 1, nc) + stats.nct.cdf(-tc, n - 1, nc)
    return float(p) if math.isfinite(p) else float(stats.norm.sf(tc - abs(nc)))


def seeds_needed(r, d, s, loc, alpha_two, power=0.8, cap=4000):
    for n in range(3, cap):
        if power_closed(n, se_closed(n, r, d, KAPPA * s, 0.0, -loc * X), loc, alpha_two) >= power:
            return n
    return None


def report(tag, rng, n, r, d, kap, gam, cstar, nu=0.0, **extra):
    y = losses(rng, REPS, n, r, d, kap, gam, cstar, nu)
    out = location(y, d)
    old, old_est = old_trend(y, d)
    loc = -float(np.asarray(cstar) @ A)
    sec = se_closed(n, r, d, kap, gam, cstar)
    row = dict(test=tag, n=n, r=r, d=d, located=float(out["located"].mean()), trend=float(out["trend"].mean()),
               within=float(out["within"].mean()), est=float(-np.nanmedian(out["theta"])),
               est_sd=float(np.nanstd(out["theta"])), se_closed=sec, trend_closed=power_closed(n, sec, loc, ALPHA / C),
               v1_trend=float(old.mean()), v1_est=float(np.median(old_est)), **extra)
    emit(**row)
    return row


def fmt(row):
    return (f"located {row['located']:.3f} trend {row['trend']:.3f}[{row['trend_closed']:.3f}] within {row['within']:.3f} "
            f"est {row['est']:+.3f} sd {row['est_sd']:.3f}[{row['se_closed']:.3f}] | v1 g-trend {row['v1_trend']:.3f} est {row['v1_est']:+.3f}")


if __name__ == "__main__":
    rng = np.random.default_rng(20261125)
    print("## V1  size under the referee's counterexamples (class optimum fixed; trend at 0.05/3 two-sided; v1 at 0.05)")
    cub = np.array([0.8, 0.0, -0.8, 0.4])
    for n in (8, 16, 40):
        for d in (0.5, 1.0):
            row = report("cubic_law", rng, n, 0.3, d, KAPPA, cub, np.zeros(4))
            print(f"registered cubic law (L = 1 + 2x^2 + (.8,0,-.8,.4)x^3, sd 0.3), n={n} d={d}: {fmt(row)}")
    for cd, e in ((-0.15, 0.5), (-0.15, 1.0), (-0.15, -1.0), (0.1, 1.0)):
        for d in (0.5, 1.0):
            row = report("curv_trend", rng, 16, 0.1, d, KAPPA * 0.3 * 2.0 ** (cd * X), 0.0, np.full(4, e), cd=cd, e=e)
            print(f"delta=0, share 0.3, curvature x2^({cd}x), centre offset {e}, r=0.1 n=16 d={d}: {fmt(row)}")
    for d in (0.5, 1.0):
        row = report("both", rng, 16, 0.1, d, KAPPA * 0.3 * 2.0 ** (-0.15 * X), 0.3 * cub, np.full(4, 0.5))
        print(f"both at once (share 0.3, cubic 0.3 x law, curvature x2^(-0.15x), offset 0.5), r=0.1 n=16 d={d}: {fmt(row)}")

    print("\n## V2  plain null and power: loc = (H delta)_c/H_cc; s = H_cc/kappa; sim[closed]")
    for r in (0.1, 0.3):
        for d in (0.5, 1.0, 2.0):
            for n in (8, 16, 40):
                for s in (0.02, 0.05, 0.1, 0.3, 0.6):
                    cells = []
                    for loc in (0.0, TAU, 0.25):
                        row = report("power", rng, n, r, d, KAPPA * s, 0.0, -loc * X, s=s, loc=loc)
                        cells.append(f"loc={loc:.3f}: located {row['located']:.2f} trend {row['trend']:.3f}[{row['trend_closed']:.3f}] "
                                     f"within {row['within']:.3f} est {row['est']:+.3f} sd {row['est_sd']:.3f}[{row['se_closed']:.3f}]")
                    print(f"r={r} d={d} n={n} s={s}: " + " | ".join(cells))

    print("\n## V3  seeds for trend power 0.8 at loc = 1/4 (two-sided 0.05/3, fixed n, closed form; guard not counted)")
    for r in (0.1, 0.3):
        for d in (0.5, 1.0, 2.0):
            cells = [f"s={s}: {seeds_needed(r, d, s, 0.25, ALPHA / C)}" for s in (0.02, 0.05, 0.1, 0.3, 0.6)]
            emit(test="seeds", r=r, d=d, cells=cells)
            print(f"r={r} d={d}: " + "   ".join(cells) + f"   | GPU-h per class-seed {4 * 0.2807:.2f}")
    print("check of two V3 cells by simulation (guard included):")
    for r, d, s in ((0.1, 1.0, 0.05), (0.3, 1.0, 0.1), (0.1, 2.0, 0.02)):
        n = seeds_needed(r, d, s, 0.25, ALPHA / C)
        row = report("seeds_check", rng, n, r, d, KAPPA * s, 0.0, -0.25 * X, s=s)
        print(f"r={r} d={d} s={s} n={n}: {fmt(row)}")

    print("\n## V4  jitter nu = 0.1 octave on the class optimum (init realisation), d = 1")
    for r, n, s in ((0.1, 16, 0.05), (0.1, 16, 0.3), (0.3, 16, 0.3)):
        for loc in (0.0, 0.25):
            row = report("jitter", rng, n, r, 1.0, KAPPA * s, 0.0, -loc * X, nu=0.1, s=s, loc=loc)
            print(f"r={r} n={n} s={s} loc={loc}: {fmt(row)}")

    print("\n## V5  a reduced-vocabulary decay fit for one class (theta x + A 2^-x on 4 widths: se x 3.54)")
    for r in (0.1, 0.3):
        for s in (0.05, 0.3):
            se1 = se_closed(1, r, 1.0, KAPPA * s, 0.0, np.zeros(4)) * 3.536
            n = math.ceil(((stats.norm.isf(0.025) + stats.norm.isf(0.2)) * se1 / 0.25) ** 2)
            emit(test="decay", r=r, s=s, seeds=n)
            print(f"r={r} s={s} d=1: seeds for power 0.8 at a constant 1/4 against a free decaying term: {n} "
                  f"({n * 4 * 0.2807:.0f} GPU-h for the class)")
