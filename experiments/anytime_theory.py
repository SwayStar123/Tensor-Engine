"""The decay exponent of averaged anytime training in the noisy quadratic (todo P1.7; T6 Part B).

Findings 2026-10-01 / 2026-10-02: the tuned peak lr of per-length cosine has horizon exponent gamma ~ 0.36, yet
the anytime schedule eta ~ t^-alpha with alpha = 1/3 loses to alpha = 1/2 (8000 steps). This file analyses the
three candidate causes in the model of `averaging_theory.py` (exact per-mode recursions, no sampling) and
prints the numbers quoted in docs/findings_log.md (2026-10-03, cloud task T6).

Derived (continuous time, t -> infinity, power-law spectrum; `averaging_theory` verifies the coefficients
against the exact recursion at large S):

  1. A schedule eta_p f(t / T) that anneals to zero (cosine, linear), and an anytime run averaged with a FINITE
     power r, have a loss of the form  B S^-nu + K N S^p / T  with S = int eta, p = 1/a + 1 - m,
     nu = (a + b - 1) / a; only the constants B, N depend on the shape. Tuned at each T they have the same horizon
     exponent  gamma = 1 - 1 / (p + nu)  (= b / (a + b) for m = 1). Averaging changes constants, not gamma.
     The LAST iterate of a non-annealed schedule is different: for p < 1 its noise is A eta_T (set by the
     top modes), so gamma_last = nu / (1 + nu) (about 1/2 here).
  2. The anytime schedule eta = e t^-alpha (S = e T^(1-alpha) / (1 - alpha)) has the tuned level
     e*(T) ~ T^(alpha - gamma). With ONE level e (no per-T tuning) the loss over the tuned loss is
        phi(x) = (p x^-nu + nu x^p) / (p + nu),     x = e / e*(T) = x_1 (T / T_1)^(gamma - alpha).
     alpha = gamma is the only exponent with a T-independent ratio, but the ratio is 1 only if the level is also
     right (x_1 = 1). The level (eta0 at the switch) is not set by the theory, so a wrong level makes the BEST
     alpha at a horizon T differ from gamma: matching the final lr to the tuned one,
     eta0 (T / t0)^-alpha = kappa eta_pk(T), eta_pk = C T^-gamma, gives
        alpha*(T) = gamma + [ln(eta0 / (kappa C)) + gamma ln t0] / ln(T / t0),
     which falls like 1 / ln(T / t0) towards gamma (from above when eta0 is too high). Heuristic (pointwise
     matching); `best_alpha` tests it against the exact recursion.
  3. The switch: the warm phase offsets the clock S (relative size (t0 / T)^(1 - alpha)) and injects noise
     int eta^2 into slow modes that is never forgotten: finite for alpha > 1/2 (then a T-independent floor that
     dominates), part of the scale-free noise term and fading for alpha < 1/2.

Not in the model: sphere renormalisation of the average, non-quadratic landscape (curvature that changes with
lr), adaptive preconditioning, momentum. The sign of the final gap to cosine is NOT reproduced (see main()).

    python -m experiments.anytime_theory --section peaks,levels,transient,finite
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from experiments.averaging_theory import Spectrum, anytime_eta, simulate, tune_noise_scale

T0 = 140          # the switch step of the 128-wide transformer runs (findings 2026-10-03)
R = 8.0           # the shipped averaging power


def model(gamma=0.36, a=1.5, m=1.0, n_max=None, t0=T0, alpha=None):
    """A spectrum whose derived gamma equals ``gamma`` (b from gamma = 1 - 1 / (p + nu)), noise scale tuned so the
    level that is best at 1000 steps is ~0.1. The target 0.36 is the *measured* peak exponent of the transformer
    (an input of the model, not a fit of the engine); nothing in the engine reads it."""
    p = 1 / a + 1 - m
    nu = 1 / (1 - gamma) - p
    b = nu * a - a + 1
    spec = Spectrum(a=a, b=b, m=m, i_max=1e9 if n_max is None else float(n_max))
    return tune_noise_scale(spec, gamma if alpha is None else alpha, t0, horizon=1000, target=0.1, power=R)


def cosine_loss(spec: Spectrum, T, peaks):
    """Loss of the last iterate of cosine-to-zero with each peak lr in ``peaks`` after T steps."""
    def eta(t):
        return peaks * 0.5 * (1 + np.cos(np.pi * (t - 1) / T))
    return simulate(spec, eta, [1e4], {T}, len(peaks))["loss"][0, :, 0]


def parabola_min(x, y):
    """Minimum of y over log-spaced x by a parabola through the best point and its neighbours."""
    k = int(np.clip(np.argmin(y), 1, len(y) - 2))
    c2, c1, c0 = np.polyfit(np.log(x[k - 1:k + 2]), np.log(y[k - 1:k + 2]), 2)
    if c2 <= 0:
        return x[k], y[k]
    lx = -c1 / (2 * c2)
    return float(np.exp(lx)), float(np.exp(c0 + c1 * lx + c2 * lx * lx))


def peaks_section(spec, horizons=(500, 1000, 2000, 4000, 8000, 16000)):
    """Tuned cosine peaks and losses; local gamma between neighbouring horizons."""
    grid = np.geomspace(0.01, 0.5, 21)
    rows = []
    for T in horizons:
        peak, loss = parabola_min(grid, cosine_loss(spec, T, grid))
        rows.append((T, peak, loss))
    out = []
    for (T1, e1, _), (T2, e2, _) in zip(rows[:-1], rows[1:]):
        out.append((T1, T2, -np.log(e2 / e1) / np.log(T2 / T1)))
    return rows, out


def anytime_level_section(spec, alpha, horizons, t0=T0, powers=(R,), n_eta=21):
    """Best eta0 (level at the switch) and loss of the averaged anytime run, per horizon and power:
    {power: [(T, eta0*, loss*)]}. ``power`` None is the last iterate."""
    grid = np.geomspace(0.01, 0.5, n_eta)
    real = [q for q in powers if q is not None]
    out = simulate(spec, lambda t: anytime_eta(float(t), grid, t0, alpha), real or [1.0], set(horizons), n_eta)["loss"]
    columns = {q: 1 + real.index(q) if q is not None else 0 for q in powers}
    return {q: [(T,) + parabola_min(grid, out[i, :, col]) for i, T in enumerate(sorted(horizons))]
            for q, col in columns.items()}


def best_alpha(spec, eta0s, alphas, horizons, t0=T0, power=R):
    """For each level eta0 and horizon: the exponent alpha with the lowest averaged loss (parabola in alpha)."""
    levels, alp = np.meshgrid(eta0s, alphas, indexing="ij")
    levels, alp = levels.ravel(), alp.ravel()
    out = simulate(spec, lambda t: anytime_eta(float(t), levels, t0, alp), [power], set(horizons), levels.size)["loss"]
    table = {}
    for i, T in enumerate(sorted(horizons)):
        grid = out[i, :, 1].reshape(len(eta0s), len(alphas))
        for j, eta0 in enumerate(eta0s):
            row = np.log(grid[j])
            k = int(np.clip(np.argmin(row), 1, len(alphas) - 2))
            c2, c1, _ = np.polyfit(alphas[k - 1:k + 2], row[k - 1:k + 2], 2)
            table[(eta0, T)] = (-c1 / (2 * c2) if c2 > 0 else alphas[int(np.argmin(row))], grid[j])
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", default="peaks,levels")
    ap.add_argument("--gamma", type=float, default=0.36)
    ap.add_argument("--m", type=float, default=1.0)
    ap.add_argument("--a", type=float, default=1.5)
    args = ap.parse_args()
    sections = args.section.split(",")
    spec = model(args.gamma, args.a, args.m)
    print(f"model a {spec.a} b {spec.b:.3f} m {spec.m} sigma2 {spec.sigma2:.4g}  derived gamma {spec.gamma:.3f} "
          f"(p {spec.p:.3f}, nu {spec.nu:.3f})")
    if "peaks" in sections:
        t = time.time()
        rows, local = peaks_section(spec)
        print("tuned cosine-to-zero peak lr and loss:", [(T, round(e, 4), round(L, 5)) for T, e, L in rows])
        print("local gamma:", [(T1, T2, round(g, 3)) for T1, T2, g in local], f"({time.time() - t:.0f}s)")
    if "alpha" in sections:
        horizons = (500, 1000, 2000, 4000, 8000, 16000, 32000)
        alphas = np.array([0.2, 0.25, 0.3, 0.36, 0.42, 0.5, 0.58, 0.67, 0.75, 0.85, 1.0])
        peaks, _ = peaks_section(spec, horizons)
        eta_pk = {T: e for T, e, _ in peaks}
        ref = anytime_level_section(spec, spec.gamma, horizons)[R]
        kappa = {T: e0 * (T / T0) ** -spec.gamma / eta_pk[T] for T, e0, _ in ref}
        print("kappa_T = (final lr of the best anytime run at alpha = gamma) / (tuned cosine peak):",
              {T: round(k, 3) for T, k in kappa.items()})
        base = dict((T, e0) for T, e0, _ in ref)[1000]
        eta0s = base * np.array([0.25, 0.5, 1.0, 2.0, 4.0])
        table = best_alpha(spec, eta0s, alphas, horizons)
        print("best alpha per (level eta0 / eta0*(1000), T): measured | pointwise-matching prediction")
        for eta0 in eta0s:
            meas = [table[(eta0, T)][0] for T in horizons]
            pred = [np.log(eta0 / (kappa[T] * eta_pk[T])) / np.log(T / T0) for T in horizons]
            print(f"  level x{eta0 / base:.2f}: measured", [round(x, 2) for x in meas], "predicted", [round(x, 2) for x in pred])
    if "gap" in sections:
        horizons = (500, 1000, 2000, 4000, 8000, 16000, 32000)
        peaks, _ = peaks_section(spec, horizons)
        cos_loss = {T: L for T, _, L in peaks}
        ref = anytime_level_section(spec, spec.gamma, horizons)[R]
        base = dict((T, e0) for T, e0, _ in ref)[1000]
        print("loss of the averaged anytime run (r = 8) over the tuned cosine loss, level fixed at x * eta0*(1000)")
        for alpha in (0.25, spec.gamma, 0.5, 0.67):
            for mult in (1.0, 1.5, 2.0):
                loss = simulate(spec, lambda t: anytime_eta(float(t), np.array([base * mult]), T0, alpha), [R],
                                set(horizons), 1)["loss"][:, 0, 1]
                print(f"  alpha {alpha:.2f} level x{mult:.1f}:", [round(L / cos_loss[T], 3) for L, T in zip(loss, horizons)])
        tuned = [L / cos_loss[T] for T, _, L in ref]
        print("  per-T tuned level, alpha = gamma:", [round(x, 3) for x in tuned])
    if "averaging" in sections:
        horizons = (500, 1000, 2000, 4000, 8000, 16000, 32000)
        powers = (None, 16.0, 8.0, 4.0, 2.0)
        peaks, _ = peaks_section(spec, horizons)
        cos_loss = {T: L for T, _, L in peaks}
        for alpha in (0.25, spec.gamma, 0.5):
            res = anytime_level_section(spec, alpha, horizons, powers=powers)
            for power in powers:
                rows = res[power]
                e = np.array([r[1] for r in rows])
                slope = np.polyfit(np.log(horizons[3:]), np.log(e[3:]), 1)[0]
                print(f"alpha {alpha:.2f} r {power}: tuned eta0 {[round(x, 4) for x in e]}, late slope {slope:.3f}, "
                      f"loss / cosine {[round(r[2] / cos_loss[r[0]], 3) for r in rows]}")
    if "sweep" in sections:
        horizons = (1000, 2000, 4000, 8000)
        alphas = (0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1.0)
        ref = anytime_level_section(spec, spec.gamma, horizons)[R]
        base = dict((T, e0) for T, e0, _ in ref)[1000]
        print("loss of the averaged anytime run per alpha, relative to the best alpha at that T (levels x eta0*(1000));")
        print("the transformer's table (findings 2026-10-01): best alpha 3/4 (1k), 2/3 (2k, 4k), 1/2 (8k); 1/3 loses to 1/2 at every T")
        for mult in (1.0, 1.25, 1.5, 2.0):
            loss = simulate(spec, lambda t: anytime_eta(float(t), np.full(len(alphas), base * mult), T0, np.array(alphas)),
                            [R], set(horizons), len(alphas))["loss"][:, :, 1]
            print(f"  level x{mult}:")
            for T, row in zip(horizons, loss):
                print(f"    T {T}: " + " ".join(f"{a:.2f}:{x / row.min() - 1:+.3f}" for a, x in zip(alphas, row)),
                      f"| best alpha {alphas[int(np.argmin(row))]:.2f}")
    if "data" in sections:
        horizons = np.array([1000, 2000, 4000, 8000.0])
        best = np.array([3 / 4, 2 / 3, 2 / 3, 1 / 2])      # findings 2026-10-01, d_model 128 seed 0, coarse alpha grid
        print("best alpha measured (findings 2026-10-01) against 1 / ln(T / t0): alpha*(T) = gamma + c / ln(T / t0)")
        for t0 in (140, 175, 250):
            x = 1 / np.log(horizons / t0)
            slope, intercept = np.polyfit(x, best, 1)
            print(f"  t0 {t0}: c {slope:.2f}, intercept (gamma) {intercept:.3f}, residuals {np.round(best - (slope * x + intercept), 3)}")
    if "ropt" in sections:
        horizons = (500, 1000, 2000, 4000, 8000, 16000, 32000)
        powers = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 64.0)
        ref = anytime_level_section(spec, spec.gamma, horizons)[R]
        base = dict((T, e0) for T, e0, _ in ref)[1000]
        print("optimal averaging power r at a FIXED level (x * eta0*(1000)); within 1% of the best loss in brackets")
        for alpha in (spec.gamma, 0.5, 0.67):
            for mult in (1.0, 1.5):
                out = simulate(spec, lambda t: anytime_eta(float(t), np.array([base * mult]), T0, alpha), list(powers),
                               set(horizons), 1)["loss"][:, 0, 1:]
                cells = []
                for row in out:
                    k = int(np.argmin(row))
                    near = [powers[j] for j in range(len(powers)) if row[j] <= 1.01 * row[k]]
                    cells.append(f"{powers[k]:g} [{min(near):g}-{max(near):g}]")
                print(f"  alpha {alpha:.2f} level x{mult:.1f}: r_opt by T {cells}")
    if "transient" in sections:
        horizons = (500, 1000, 2000, 4000, 8000, 16000, 32000)
        for alpha in (0.25, spec.gamma, 0.5, 0.67, 0.8):
            ref = None
            for t0 in (1, 35, 140, 560):
                rows = anytime_level_section(spec, alpha, horizons, t0=t0)[R]
                loss = np.array([r[2] for r in rows])
                ref = loss if ref is None else ref
                print(f"alpha {alpha:.2f} t0 {t0:4d}: tuned loss / (t0 = 1) {[round(x, 3) for x in loss / ref]}")
    if "finite" in sections:
        horizons = (500, 1000, 2000, 4000, 8000, 16000, 32000, 64000)
        for n_max in (50, 200):
            fin = model(args.gamma, args.a, args.m, n_max=n_max)
            peaks, local = peaks_section(fin, horizons)
            print(f"N = {n_max} modes: local cosine gamma {[round(g, 3) for _, _, g in local]}")
            ref = anytime_level_section(fin, 0.5, horizons)[R]
            e = np.array([r[1] for r in ref])
            print("   tuned eta0 at alpha = 1/2:", [round(x, 4) for x in e])
    if "levels" in sections:
        horizons = (300, 500, 1000, 2000, 4000, 8000, 16000, 32000)
        for alpha in (0.25, args.gamma, 0.5):
            rows = anytime_level_section(spec, alpha, horizons)[R]
            e = np.array([r[1] for r in rows])
            slope = np.polyfit(np.log(horizons), np.log(e), 1)[0]
            print(f"alpha {alpha:.2f}: tuned eta0 by T", [(T, round(x, 4)) for T, x, _ in rows],
                  f"slope {slope:.3f} (derived alpha - gamma = {alpha - spec.gamma:.3f})")


if __name__ == "__main__":
    main()
