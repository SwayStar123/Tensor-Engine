"""Monte Carlo check of the release protocol's power analysis (PROTOCOL.md, "Noise floor and power").

Runs the protocol's own estimator on a synthetic quadratic landscape L = κ(x − x*)²/2 in log2 lr (κ = 1, x* = d)
with independent per-run loss noise σ = r·κh² and a per-seed common loss shift of std offset·σ: a 7-point half-octave
grid (2-point edge extension), seed 1 on the full grid, the other seeds at seed 1's best point ± 1, seeds averaged,
`analyze.parabola_fit`; gate 2.1 through the weighted `verdicts.drift_fixed` / `drift_negative` (each fit's offset from its
centre point weights it) at `analyze.drift_tolerance`.
Also HDiT's drift test (`hdit_power`): the shipped `hf_transfer` path (grid centring, shifts, extensions, edge ->
undetermined, `arm_stats`, `engine_verdict`) on synthetic per-condition losses at its sweeps' coordinates and τ = h/(2D),
and the chance that all nine sweeps pass at a fixed optimum.
Validation of the derived formulas only; nothing here feeds the protocol.

    python -m experiments.optimum_power     # ~3 min
"""
from __future__ import annotations

import math
from dataclasses import replace
from functools import partial

import numpy as np

from experiments import verdicts
from experiments.hdit_transfer import SWEEPS, Protocol
from experiments.hf_transfer import LOG2_STEP, SEEDS, arm_fits, arm_stats, engine_verdict, grid_centres, plan
from experiments.release.analyze import drift_tolerance, parabola_fit

H = 0.5
WIDTHS = (256, 512, 1024, 2048)
DRAWS = 4000


def se_formula(r, d, seeds):
    """Small-noise SE of the 3-point vertex: σ √((1 + 12 d²/h²) / (2 s)) / (κ h), with σ/(κh) = r h."""
    return r * H * math.sqrt((1 + 12 * d**2 / H**2) / (2 * seeds))


def vertex(centre, means):
    """Vertex of the parabola through (centre − h, centre, centre + h); no argmin re-selection, no fallback."""
    low, mid, high = means
    return centre + H * (low - high) / (2 * (low - 2 * mid + high))


def fixed_window(rng, r, d, seeds):
    """The vertex fit alone: points −h, 0, h around a known centre, every seed at each, no selection."""
    return vertex(0.0, [(x - d) ** 2 / 2 + r * H**2 * rng.standard_normal(seeds).mean() for x in (-H, 0.0, H)])


def estimate(rng, r, d, seeds, offset, restricted=False):
    """One landscape through the protocol's sweep and fit: (the vertex, its offset from the fit's centre point), nan where
    the protocol leaves it undetermined; restricted fits the vertex on the points every seed ran."""
    sigma = r * H**2

    def run(x, shift):
        return (x - d) ** 2 / 2 + shift + sigma * rng.standard_normal()

    shifts = offset * sigma * rng.standard_normal(seeds)
    curve = {x: [run(x, shifts[0])] for x in (H * (i - 3) for i in range(7))}
    while True:
        xs = sorted(curve)
        best = min(xs, key=lambda x: curve[x][0])
        if best not in (xs[0], xs[-1]):
            break
        step = -H if best == xs[0] else H
        for k in (1, 2):
            curve[best + k * step] = [run(best + k * step, shifts[0])]
    for seed in range(1, seeds):
        for x in (best - H, best, best + H):
            curve[x].append(run(x, shifts[seed]))
    if restricted:
        x = vertex(best, [float(np.mean(curve[x])) for x in (best - H, best, best + H)])
        return x, x - best
    xs = sorted(curve)
    try:
        return parabola_fit(xs, [float(np.mean(curve[x])) for x in xs])
    except ValueError:    # the seed-averaged minimum is a grid edge: the protocol leaves it undetermined (gate 2.1 not PASS)
        return math.nan, math.nan


def spread(sample, d):
    """The sd of the determined fits about d."""
    return float(np.nanstd(np.asarray(sample) - d))


def robust_spread(sample):
    """The 5-95% half-width over 1.645: the sd of a normal, insensitive to the vertex ratio's heavy tails."""
    low, high = np.nanquantile(sample, (0.05, 0.95))
    return float((high - low) / (2 * 1.645))


def hdit_passes(rng, r, xs, beta, tau):
    """One HDiT sweep over coordinates ``xs`` (doublings from the proxy) through the shipped path: per-condition
    {(k, seed): loss} dicts on L = (log2 lr − (centre + βx))²/2 plus a per-seed shift (sd σ) and run noise (sd σ), σ = r h² (h = LOG2_STEP),
    filled as `plan` asks; whether `engine_verdict` passes."""
    p = replace(Protocol(), proxy=0)
    conds = sorted(xs, key=lambda x: (abs(x), x))
    sigma = r * LOG2_STEP**2
    shifts = {(x, seed): sigma * rng.standard_normal() for x in conds for seed in SEEDS}
    vals = {x: {} for x in conds}
    while True:
        starts, dead = grid_centres(conds, lambda a, b: abs(a - b), p, vals.__getitem__)
        wanted = [(x, point) for x in conds if x not in dead and starts[x] is not None for point in plan(vals[x], starts[x], p)[0]]
        if not wanted:
            break
        for x, (k, seed) in wanted:
            loss = (k * LOG2_STEP - (p.centre + beta * x)) ** 2 / 2 + shifts[x, seed] + sigma * rng.standard_normal()
            vals[x][k, seed] = loss
    fits = arm_fits(conds, starts, dead, vals.__getitem__, p, SEEDS)
    return engine_verdict(arm_stats(conds, fits, tau))["pass"]


def hdit_power(rng, r, xs, draws=DRAWS):
    """P(`engine_verdict` passes) over coordinates ``xs`` at slope β = +τ, −τ (the null's edge: size), 0 (power) and 2τ
    (mutant)."""
    tau = verdicts.drift_tolerance(max(xs))
    rates = [float(np.mean([hdit_passes(rng, r, xs, beta, tau) for _ in range(draws)])) for beta in (tau, -tau, 0.0, 2 * tau)]
    return tau, *rates


GATE_RATIOS = (0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0)


def gate_21_table(rng, ratios, draws=DRAWS):
    """Gate 2.1 at s = 3, offset 1σ, four widths (2 df), optima through the protocol's estimator: the engine's pass rate of
    `drift_fixed` at slope β per doubling (null edge ±τ: size; 0: power; 2τ: mutant) and SP's of `drift_negative` at
    β = 0 (size) and −0.5 (realistic)."""
    axis = [math.log2(width) for width in WIDTHS]
    centred = [x - sum(axis) / len(axis) for x in axis]
    taus = {arch: drift_tolerance(arch) for arch in ("llama", "deepseek")}
    print(f"Gate 2.1, s = 3, offset 1σ, 4 widths (2 df), weighted fit ({draws} draws per cell); τ: "
          + ", ".join(f"{arch} {tau:.3f}" for arch, tau in taus.items()))
    print("  r      " + "  |  ".join(f"{arch}: edge +τ / -τ   β=0   β=2τ" for arch in taus) + "  |  SP β=0   β=-0.5")
    for r in ratios:
        slopes = {0.0, -0.5}.union(*({tau, -tau, 2 * tau} for tau in taus.values()))
        fits = {beta: [list(zip(*(estimate(rng, r, beta * x, 3, 1.0) for x in centred))) for _ in range(draws)] for beta in slopes}

        def rate(test, beta):
            return float(np.mean([test(axis, *fit) for fit in fits[beta]]))

        cells = []
        for tau in taus.values():
            fixed = partial(verdicts.drift_fixed, tolerance=tau)
            cells.append(f"{rate(fixed, tau):.3f} / {rate(fixed, -tau):.3f}   {rate(fixed, 0.0):.3f}   {rate(fixed, 2 * tau):.3f}")
        print(f"  {r:<6} " + "  |  ".join(cells) + f"  |  {rate(verdicts.drift_negative, 0.0):.3f}   {rate(verdicts.drift_negative, -0.5):.3f}")


def hdit_report(rng):
    print(f"HDiT engine verdict through the shipped path, the sweeps' coordinates (3 conditions: 1 df, 4: 2 df), s = 3, "
          f"offset 1σ, {DRAWS} draws: P(pass) at β = +τ / -τ (size), β = 0 (power), β = 2τ (mutant)")
    power = {}
    for xs in sorted({sweep.xs for sweep in SWEEPS.values()}, key=len):
        for r in (0.25, 0.5, 1.0):
            tau, up, down, power[len(xs), r], mutant = hdit_power(rng, r, xs)
            print(f"  x = {xs} τ = {tau:.3f}  r={r:<5} edge {up:.3f}/{down:.3f}  β=0 {power[len(xs), r]:.3f}  β=2τ {mutant:.3f}")
    print("P(all nine sweeps pass | engine fixed), the sweeps' power rates multiplied (independent draws; the real sweeps "
          "share the proxy's runs):")
    for r in (0.25, 0.5, 1.0):
        total = math.prod(power[len(sweep.xs), r] for sweep in SWEEPS.values())
        print(f"  r={r:<5} {total:.2g}")


def main():
    rng = np.random.default_rng(0)
    print("Vertex SE (octaves), fixed window, s = 3: small-noise formula vs MC robust sd (20000 draws)")
    for r in (0.05, 0.1, 0.25, 0.5):
        cells = []
        for d in (0.0, 0.125, 0.25):
            mc = robust_spread([fixed_window(rng, r, d, 3) for _ in range(20000)])
            cells.append(f"d={d}: {se_formula(r, d, 3):.4f} vs {mc:.4f}")
        print(f"  r={r:<5} " + "  ".join(cells))

    print("Protocol estimator SE (octaves) vs seeds; offset 0 / 1σ; [restricted fit, offset 1σ, robust sd] (5000 draws)")
    for r in (0.25, 0.5, 1.0):
        for d in (0.0, 0.25):
            cells = []
            for seeds in (3, 8, 16):
                full = [spread([estimate(rng, r, d, seeds, off)[0] for _ in range(5000)], d) for off in (0.0, 1.0)]
                restricted = robust_spread([estimate(rng, r, d, seeds, 1.0, True)[0] for _ in range(5000)])
                cells.append(f"s={seeds}: {full[0]:.3f}/{full[1]:.3f} [{restricted:.3f}]")
            print(f"  r={r:<5} d={d:<5} " + "  ".join(cells))

    gate_21_table(rng, GATE_RATIOS)

    hdit_report(rng)


if __name__ == "__main__":
    main()
