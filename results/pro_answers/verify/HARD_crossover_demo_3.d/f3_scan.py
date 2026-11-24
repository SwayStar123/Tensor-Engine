"""Focus 3: the proposed class location scan (answer section 3.4, P2), re-implemented from its text.
Per width a least-squares cubic through five seed-mean losses one octave apart, c*_k its interior minimum,
theta = sum_k a_k c*_k, se by the delta method on per-seed fits, t with n - 1 df; guard "located"; looks at n/2 and n
at 1/4 and 3/4 of each level; "within" by two one-sided tests at 0.05, FAIL by a minimum-effect test at 0.05/3.

    python f3_scan.py model          # size and power in the quadratic model M
    python f3_scan.py shape [JSON]   # the statistic without noise on non-cubic curves (JSON: `f3_curves.py`'s output),
                                     # beside the shipped gate's estimand on the same curves (PYTHONPATH: repo root)
"""
import json
import sys

import numpy as np
from scipy import stats
from scipy.interpolate import CubicSpline

TAU, KAPPA = 1 / 12, 4.0
POINTS = np.arange(-2.0, 2.01, 1.0)
DESIGN = np.vander(POINTS, 4, increasing=True)
FIT = np.linalg.pinv(DESIGN)
X = np.arange(4.0)
A = (X - X.mean()) / ((X - X.mean()) ** 2).sum()
LOOKS = ((0.5, 0.25), (1.0, 0.75))


def minimum(beta):
    """The interior minimum of the cubic with coefficients beta (..., 4) inside the scan, nan where it has none."""
    b1, b2, b3 = beta[..., 1], beta[..., 2], beta[..., 3]
    with np.errstate(all="ignore"):
        disc = np.sqrt(b2 * b2 - 3 * b1 * b3)
        root = np.where(np.abs(b3) > 1e-12, (-b2 + disc) / (3 * np.where(b3 == 0, 1, b3)), -b1 / (2 * b2))
    ok = np.isfinite(root) & (2 * b2 + 6 * b3 * root > 0) & (np.abs(root) <= POINTS[-1])
    return np.where(ok, root, np.nan)


def decide(losses):
    """Per replication: (verdict in {"within", "FAIL", "none"}, located, theta at the last look read). ``losses``:
    (reps, seeds, widths, points)."""
    reps = losses.shape[0]
    verdict = np.full(reps, "none", dtype=object)
    located_any = np.zeros(reps, bool)
    theta_last = np.full(reps, np.nan)
    for fraction, share in LOOKS:
        n = int(round(fraction * losses.shape[1]))
        beta = losses[:, :n] @ FIT.T                      # (reps, n, widths, 4)
        mean = beta.mean(1)
        centre = minimum(mean)                            # (reps, widths)
        curvature = 2 * beta[..., 2] + 6 * beta[..., 3] * centre[:, None, :]
        slope = beta[..., 1] + 2 * beta[..., 2] * centre[:, None, :] + 3 * beta[..., 3] * centre[:, None, :] ** 2
        with np.errstate(all="ignore"):
            shown = (curvature.mean(1) / (curvature.std(1, ddof=1) / np.sqrt(n))
                     > stats.t.ppf(1 - 0.01 * share, n - 1)).all(1)
            score = -(slope / curvature.mean(1)[:, None, :]) @ A      # per-seed influence on theta
            theta = centre @ A
            se = score.std(1, ddof=1) / np.sqrt(n)
        located = shown & np.isfinite(theta)
        within_t, fail_t = stats.t.ppf(1 - 0.05 * share, n - 1), stats.t.ppf(1 - 0.05 / 3 * share, n - 1)
        open_ = verdict == "none"
        within = located & (theta + within_t * se < TAU) & (theta - within_t * se > -TAU)
        fail = located & ((theta - fail_t * se > TAU) | (theta + fail_t * se < -TAU))
        verdict[open_ & within] = "within"
        verdict[open_ & fail & ~within] = "FAIL"
        located_any |= located
        theta_last = np.where(open_, theta, theta_last)
    return verdict, located_any, theta_last


def model(reps=4000):
    print("M: L_k(u) = (s kappa / 2)(u - e - theta x_k)^2 + r N(0, 1), kappa g^2 = 1, centre offset e = 0.3")
    print("r     s     n   theta  within  FAIL   located   mean theta   sd theta [0.106 r/(s sqrt n)]")
    rng = np.random.default_rng(11)
    for r in (0.1, 0.3):
        for s in (0.05, 0.1, 0.3):
            for n in (8, 16, 40):
                for theta in (0.0, TAU, 0.25):
                    centre = 0.3 + theta * X
                    clean = s * KAPPA / 2 * (POINTS[None, :] - centre[:, None]) ** 2
                    losses = clean + r * rng.standard_normal((reps, n, 4, 5))
                    verdict, located, found = decide(losses)
                    print(f"{r:<5} {s:<5} {n:<3} {theta:.3f}  {np.mean(verdict == 'within'):.3f}   "
                          f"{np.mean(verdict == 'FAIL'):.3f}  {located.mean():.3f}     {np.nanmean(found):+.3f}       "
                          f"{np.nanstd(found):.3f} [{0.106 * r / (s * np.sqrt(n)):.3f}]", flush=True)


def reading(shape, theta, offset):
    """The statistic without noise where every width's curve is ``shape`` moved to offset + theta x_k."""
    centres = offset + theta * X
    found = np.array([minimum(FIT @ shape(POINTS - c)) for c in centres])
    return float(found @ A), found - centres


def gate_reading(shape, theta, offset):
    """The shipped gate's estimand on the same curves: `verdicts.interpolant_minimum` on seven half-octave points
    (nan where a width's minimum is on the grid's edge: the plan extends there)."""
    from experiments import verdicts
    grid = np.arange(-1.5, 1.51, 0.5)
    centres = offset + theta * X
    found = np.array([verdicts.interpolant_minimum(grid, shape(grid - c))[0] for c in centres])
    return float(found @ A) if (np.abs(found) < 1.5).all() else np.nan


def shape(path=None):
    wells = lambda v: 1 + (v + 0.5) ** 4 / 4 - 1.4 * (v + 0.5) ** 3 / 3 + 0.2 * (v + 0.5) ** 2
    curves = {"registered cubic c = 0.8": lambda v: 1 + 2 * v**2 + 0.8 * v**3,
              "registered double well (minimum at 0.5)": lambda v: wells(v + 0.5 - 0.5),
              "flat bottom v^4 / 4": lambda v: v**4 / 4,
              "parabola + flat bottom 0.2 v^2 + v^4 / 4": lambda v: 0.2 * v**2 + v**4 / 4,
              "parabola + wall 0.4 v^2 + 0.05 * 4^v": lambda v: 0.4 * v**2 + 0.05 * 4.0**v}
    if path:
        for name, (grid, mean) in json.load(open(path)).items():
            spline = CubicSpline(np.asarray(grid), np.asarray(mean), extrapolate=True)
            fine = np.linspace(grid[0] + 3.1, grid[-1] - 2.4, 4001)    # the scan stays inside the measured range
            best = fine[np.argmin(spline(fine))]
            curves[f"engine toy, {name}"] = lambda v, spline=spline, best=best: spline(v + best)
    print("statistic without noise: theta read at true theta = 0, tau, 1/4 (class offset 0, 0.3, -0.3); a fixed curve "
          "moved along its lr; [the shipped gate's estimand on the same curve]")
    for name, curve in curves.items():
        fine = np.linspace(-1.5, 1.5, 30001)
        true = fine[np.argmin(curve(fine))]
        moved = lambda v, curve=curve, true=true: curve(v + true)
        cells = []
        for theta in (0.0, TAU, 0.25):
            cells.append(f"{theta:.3f}: " + " / ".join(f"{reading(moved, theta, e)[0]:+.3f}" for e in (0.0, 0.3, -0.3))
                         + " [" + " / ".join(f"{gate_reading(moved, theta, e):+.3f}" for e in (0.0, 0.3, -0.3)) + "]")
        print(f"  {name}:\n      " + "; ".join(cells))


if __name__ == "__main__":
    {"model": model, "shape": lambda: shape(sys.argv[2] if len(sys.argv) > 2 else None)}[sys.argv[1]]()
