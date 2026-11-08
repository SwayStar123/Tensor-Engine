"""Monte Carlo check of the release protocol's power analysis (PROTOCOL.md, "Noise floor and power").

Runs the protocol's own estimator on a synthetic quadratic landscape L = κ(x − x*)²/2 in log2 lr (κ = 1, x* = d)
with independent per-run loss noise σ = r·κh² and a per-seed common loss shift of std offset·σ: a 7-point half-octave
grid (2-point edge extension), seed 1 on the full grid, the other seeds at seed 1's best point ± 1, seeds averaged,
`analyze.parabola_fit`; the replaced gate 2.1 residual-SE test, the weighted `verdicts.drift_fixed` / `drift_negative` (each fit's offset
from its centre point weights it), at `analyze.drift_tolerance`: kept as the record behind HDiT's power (and
`hf_transfer` / `hdit`, which still use `drift_fixed`); gate 2.1 is now `verdicts.optimum_drift`.
Also HDiT's drift test (`hdit_power`): the shipped `hf_transfer` path (grid centring, shifts, extensions, edge ->
undetermined, `arm_stats`, `engine_verdict`) on synthetic per-condition losses at its sweeps' coordinates and τ = h/(2D),
and the chance that all nine sweeps pass at a fixed optimum.
Validation of the derived formulas only; nothing here feeds the protocol.

    python -m experiments.optimum_power     # ~3 min
    python -m experiments.optimum_power --options    # power and cost of gate 2.1's and HDiT's options
"""
from __future__ import annotations

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments import verdicts
from experiments.hdit_jupiter import budget
from experiments.hdit_jupiter.config import JUPITER
from experiments.hdit_transfer import AXES, SWEEPS, Protocol, scaled
from experiments.hf_transfer import LOG2_STEP, SEEDS, arm_fits, arm_stats, engine_verdict, grid_centres, plan
from experiments.release import sweep as release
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


def hdit_fits(rng, r, xs, beta, seeds=SEEDS):
    """One HDiT sweep over coordinates ``xs`` (doublings from the proxy) through the shipped path: per-condition
    {(k, seed): loss} dicts on L = (log2 lr − (centre + βx))²/2 plus a per-seed shift (sd σ) and run noise (sd σ), σ = r h² (h = LOG2_STEP),
    filled as `plan` asks; the conditions and the engine's fits there."""
    p = replace(Protocol(), proxy=0)
    conds = sorted(xs, key=lambda x: (abs(x), x))
    sigma = r * LOG2_STEP**2
    shifts = {(x, seed): sigma * rng.standard_normal() for x in conds for seed in seeds}
    vals = {x: {} for x in conds}
    while True:
        starts, dead = grid_centres(conds, lambda a, b: abs(a - b), p, vals.__getitem__)
        wanted = [(x, point) for x in conds if x not in dead and starts[x] is not None for point in plan(vals[x], starts[x], p, seeds)[0]]
        if not wanted:
            break
        for x, (k, seed) in wanted:
            loss = (k * LOG2_STEP - (p.centre + beta * x)) ** 2 / 2 + shifts[x, seed] + sigma * rng.standard_normal()
            vals[x][k, seed] = loss
    return conds, arm_fits(conds, starts, dead, vals.__getitem__, p, seeds)


def hdit_passes(rng, r, xs, beta, tau):
    """Whether `engine_verdict` passes on `hdit_fits`' sweep."""
    conds, fits = hdit_fits(rng, r, xs, beta)
    return engine_verdict(arm_stats(conds, fits, tau))["pass"]


def hdit_power(rng, r, xs, draws=DRAWS):
    """P(`engine_verdict` passes) over coordinates ``xs`` at slope β = +τ, −τ (the null's edge: size), 0 (power) and 2τ
    (mutant)."""
    tau = verdicts.drift_tolerance(max(xs))
    rates = [float(np.mean([hdit_passes(rng, r, xs, beta, tau) for _ in range(draws)])) for beta in (tau, -tau, 0.0, 2 * tau)]
    return tau, *rates


GATE_RATIOS = (0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0)


def gate_21_table(rng, ratios, draws=DRAWS):
    """The replaced gate 2.1 (now `verdicts.optimum_drift`) at s = 3, offset 1σ, four widths (2 df), optima through the
    protocol's estimator: the engine's pass rate of `drift_fixed` at slope β per doubling (null edge ±τ: size; 0: power; 2τ: mutant)
    and SP's of `drift_negative` at β = 0 (size) and −0.5 (realistic)."""
    axis = [math.log2(width) for width in WIDTHS]
    centred = [x - sum(axis) / len(axis) for x in axis]
    taus = {arch: drift_tolerance(arch) for arch in ("llama", "deepseek")}
    print(f"Gate 2.1, s = 3, offset 1σ, 4 widths (2 df), weighted fit ({draws} draws per cell); τ: "
          + ", ".join(f"{arch} {tau:.3f}" for arch, tau in taus.items()))
    print("  r      " + "  |  ".join(f"{arch}: edge +τ / -τ   β=0   β=2τ" for arch in taus) + "  |  SP β=0   β=-0.5")
    weighting = []
    for r in ratios:
        slopes = {0.0, -0.5}.union(*({tau, -tau, 2 * tau} for tau in taus.values()))
        fits = {beta: [list(zip(*(estimate(rng, r, beta * x, 3, 1.0) for x in centred))) for _ in range(draws)] for beta in slopes}

        def rate(test, beta):
            return float(np.mean([test(axis, *fit) for fit in fits[beta]]))

        def weighted_rate(variant, beta, tau):
            """`drift_fixed`'s pass rate with its weights from the fit's offsets, the true ones or none."""
            def offsets(optima, fitted):
                return {"shipped": fitted, "true": [beta * x - (o - f) for x, o, f in zip(centred, optima, fitted)],
                        "unweighted": [0.0] * len(axis)}[variant]

            return float(np.mean([verdicts.drift_fixed(axis, fit[0], offsets(*fit), tau) for fit in fits[beta]]))

        cells = []
        for tau in taus.values():
            fixed = partial(verdicts.drift_fixed, tolerance=tau)
            cells.append(f"{rate(fixed, tau):.3f} / {rate(fixed, -tau):.3f}   {rate(fixed, 0.0):.3f}   {rate(fixed, 2 * tau):.3f}")
        print(f"  {r:<6} " + "  |  ".join(cells)
              + f"  |  {rate(verdicts.drift_negative, 0.0):.3f}   {rate(verdicts.drift_negative, -0.5):.3f}")
        tau = taus["llama"]
        sizes = ["{:.3f} / {:.3f}".format(*(weighted_rate(variant, beta, tau) for beta in (tau, -tau)))
                 for variant in ("shipped", "true", "unweighted")]
        weighting.append(f"  {r:<6} " + "   ".join(sizes))
    print("Llama size at +τ / -τ by the drift fit's weights: shipped (estimated offsets)   true offsets'   unweighted")
    print("\n".join(weighting))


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


OPTION_DRAWS = 2000    # binomial half-width at 95%: 0.022 at a rate of 0.5, 0.0095 at 0.05
OPTION_RATIOS = (0.25, 0.5, 1.0)
ARCHS = ("llama", "deepseek")
WIDTH_SETS = {4: WIDTHS, 5: (128, *WIDTHS), 6: (128, *WIDTHS, 4096)}    # release widths: +1 = 128, +2 = 128 and 4096
W_ARMS = ("sp", "mup", "engine")    # the arms `release.sweep.generate` runs at W
SIDES = (0, 1, -1)    # the true slope in units of τ: power, then the two edges of the null (size)
SEED_RUNS = 3    # runs a curve adds per seed beyond the first (best ± 1)
# (name, conditions or widths added (release: 4 / 5 / 6 widths; HDiT: sweeps grown to that many conditions), seeds, pooled)
RELEASE_OPTIONS = [("protocol: 4 widths, s 3", 4, 3, False), ("1. +1 width (128)", 5, 3, False),
                   ("1. +2 widths (128, 4096)", 6, 3, False), ("2. s 6", 4, 6, False), ("2. s 12", 4, 12, False),
                   ("3. pooled", 4, 3, True), ("4. pooled + 1 width", 5, 3, True), ("4. pooled + 2 widths", 6, 3, True),
                   ("4. pooled + s 6", 4, 6, True), ("4. pooled + 1 width + s 6", 5, 6, True)]
HDIT_OPTIONS = [("shipped: 3 / 4 conditions, s 3", None, 3, False), ("1. 4 conditions each", 4, 3, False),
                ("1. 5 conditions each", 5, 3, False), ("2. s 6", None, 6, False), ("2. s 12", None, 12, False),
                ("3. pooled", None, 3, True), ("4. pooled + 4 conditions", 4, 3, True),
                ("4. pooled + s 6", None, 6, True), ("4. pooled + 4 conditions + s 6", 4, 6, True)]


def pooled_fixed(fits, taus):
    """`verdicts.drift_fixed` per fit with one residual variance pooled over the determined ``fits`` ((axis, optima,
    offsets), None where undetermined: it fails and leaves the pool), df = Σ (k − 2); each slope keeps its own sxx.
    Assumes equal vertex noise across the pooled fits, up to the vertex weights."""
    lines = [fit and verdicts.weighted_line(*fit) for fit in fits]
    live = [line for line in lines if line]
    if not live:
        return [False] * len(fits)
    df = sum(len(fit[0]) - 2 for fit in fits if fit)
    variance = sum(line.residual for line in live) / df
    quantile = float(stats.t.isf(verdicts.LEVEL, df))
    return [bool(line) and abs(line.slope) + quantile * math.sqrt(variance / line.sxx) < tau
            for line, tau in zip(lines, taus)]


def release_fit(rng, r, beta, widths, seeds):
    """One engine W curve through the protocol's estimator at slope ``beta`` per doubling: (axis, optima, offsets), None
    when a width's optimum is undetermined."""
    axis = [math.log2(width) for width in widths]
    points = [estimate(rng, r, beta * (x - sum(axis) / len(axis)), seeds, 1.0) for x in axis]
    return None if any(math.isnan(optimum) for optimum, _ in points) else (axis, *map(list, zip(*points)))


def release_passes(fits, taus, pooled):
    """Per draw, [Llama passes, DeepSeek passes] on ``fits`` = (Llama's, DeepSeek's) lists of `release_fit`."""
    if pooled:
        return np.array([pooled_fixed(pair, taus) for pair in zip(*fits)])
    return np.array([[fit is not None and verdicts.drift_fixed(*fit, tau) for fit, tau in zip(pair, taus)] for pair in zip(*fits)])


def release_cell(rng, r, count, seeds, draws):
    """Gate 2.1's pass rates {(pooled, arch, side): rate}, the fits pooled over both architectures or tested alone;
    arch "both": both pass, at slope 0. An edge's partner fit is at slope 0 (a linear truth's residuals do not depend on
    the slope)."""
    taus = [drift_tolerance(arch) for arch in ARCHS]
    fits = {side: [[release_fit(rng, r, side * tau, WIDTH_SETS[count], seeds) for _ in range(draws)] for tau in taus]
            for side in SIDES}
    out = {}
    for pooled in (False, True):
        for side in SIDES:
            for i, arch in enumerate(ARCHS):
                pair = (fits[side][0], fits[0][1]) if i == 0 else (fits[0][0], fits[side][1])
                out[pooled, arch, side] = release_passes(pair, taus, pooled)[:, i].mean()
        out[pooled, "both", 0] = release_passes((fits[0][0], fits[0][1]), taus, pooled).all(axis=1).mean()
    return out


def grown(xs, count):
    """``xs`` with conditions added below the proxy until there are ``count`` (None: as they are)."""
    return tuple(range(min(xs) - max(0, (count or 0) - len(xs)), min(xs))) + tuple(xs)


def hdit_cell(rng, r, count, seeds, draws):
    """{(pooled, side): the nine sweeps' pass rates, then all nine at once} through the shipped path, the sweeps grown
    to ``count`` conditions; pooled: one residual variance over the nine engine fits (df Σ (k − 2))."""
    sweeps = [grown(sweep.xs, count) for sweep in SWEEPS.values()]
    taus = [verdicts.drift_tolerance(max(xs)) for xs in sweeps]
    out = {}
    for side in SIDES:
        passes = {False: [], True: []}
        for _ in range(draws):
            drawn = [hdit_fits(rng, r, xs, side * tau, tuple(range(1, seeds + 1))) for xs, tau in zip(sweeps, taus)]
            passes[False].append([engine_verdict(arm_stats(conds, fits, tau))["pass"] for (conds, fits), tau in zip(drawn, taus)])
            passes[True].append(pooled_fixed([None if any(f.optimum is None for f in fits) else
                                              (conds, [f.optimum for f in fits], [f.optimum - f.best * LOG2_STEP for f in fits])
                                              for conds, fits in drawn], taus))
        for pooled, rows in passes.items():
            out[pooled, side] = [*np.mean(rows, axis=0), float(np.mean([all(row) for row in rows]))]
    return out


def release_added_hours(variant, count, seeds):
    """W GPU-hours per variant added by ``count`` widths and ``seeds`` over the protocol's: (Engine's curves, every arm's)."""
    def hours(widths, seeds):
        runs = release.PROTOCOL["grid_points"]["W"] + SEED_RUNS * (seeds - 1)
        return sum(runs * release.run_gpu_hours(variant, "W", arch, width) for arch in ARCHS for width in widths)
    added = hours(WIDTH_SETS[count], seeds) - hours(WIDTHS, len(release.PROTOCOL["seeds"]))
    return added, added * len(W_ARMS)


def hdit_added_hours(count, seeds):
    """HDiT GPU-hours added by growing the sweeps to ``count`` conditions and ``seeds`` over `budget`'s TYPICAL plan (8
    seed-1 runs per curve and SEED_RUNS per further seed): (Engine's curves, every arm's); the proxy's extra seeds
    are counted once (Engine; SP and Engine)."""
    def runs(seeds):
        return budget.TYPICAL["grid"] - SEED_RUNS * (len(SEEDS) - 1) + SEED_RUNS * (seeds - 1)

    def seconds(name, x):
        return budget.run_seconds(JUPITER, tuple(scaled(v, x) if axis in SWEEPS[name].axes else v for axis, v in zip(AXES, JUPITER.proxy)))

    engine = every = 0.0
    for name, sw in SWEEPS.items():
        added = (sum(runs(seeds) * seconds(name, x) for x in grown(sw.xs, count) if x)
                 - sum(runs(len(SEEDS)) * seconds(name, x) for x in sw.xs if x))
        engine, every = engine + added, every + added * len(sw.arms)
    proxy = SEED_RUNS * (seeds - len(SEEDS)) * budget.run_seconds(JUPITER, JUPITER.proxy)
    return (engine + proxy) / 3600, (every + 2 * proxy) / 3600


def rate_text(rate, draws, edge=False):
    """A rate to 2 digits; at a null's edge, ``*`` where its 95% binomial lower bound exceeds LEVEL (size not held)."""
    flag = edge and rate - 1.96 * math.sqrt(rate * (1 - rate) / draws) > verdicts.LEVEL
    return f"{rate:.2f}{'*' if flag else ''}"


def run_cells(rng, function, keys):
    """``function(rng, r, *key, OPTION_DRAWS)`` for every ratio and key, in processes: {(r, key): result}."""
    jobs = [(r, key) for r in OPTION_RATIOS for key in keys]
    with ProcessPoolExecutor() as pool:
        children = rng.spawn(len(jobs))
        futures = [pool.submit(function, child, r, *key, OPTION_DRAWS) for (r, key), child in zip(jobs, children)]
        return {job: future.result() for job, future in zip(jobs, futures)}


def options_report(rng):
    """The options for giving gate 2.1 and HDiT's nine sweeps power, as markdown tables: pass rates of a truly fixed
    engine (power), at the null's edges ±τ (size; * = not held), and added GPU-hours (Engine's curves / every arm)."""
    taus = {arch: drift_tolerance(arch) for arch in ARCHS}
    cells = run_cells(rng, release_cell, sorted({(count, seeds) for _, count, seeds, _ in RELEASE_OPTIONS}))
    print(f"Gate 2.1 (release): {OPTION_DRAWS} draws per cell, s seeds at best ± 1, offset 1σ, τ " +
          ", ".join(f"{a} {t:.3f}" for a, t in taus.items())
          + "; power = P(pass | slope 0); size = P(pass | slope +τ / −τ)."
          " Pooled rows assume Llama and DeepSeek share the vertex noise (each has its own r̂ in practice: the"
          " lower-noise one's pooled test is anti-conservative)\n")
    print("| option | +GPU-h small | +GPU-h medium | r | Llama power | Llama size | DeepSeek power | DeepSeek size "
          "| both pass |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, count, seeds, pooled in RELEASE_OPTIONS:
        cost = [release_added_hours(v, count, seeds) for v in ("small", "medium")]
        for r in OPTION_RATIOS:
            out = cells[r, (count, seeds)]
            row = [f"{out[pooled, a, 0]:.2f} | "
                   + " / ".join(rate_text(out[pooled, a, s], OPTION_DRAWS, True) for s in (1, -1)) for a in ARCHS]
            hours = " | ".join(f"{e:.0f} / {a:.0f}" for e, a in cost)
            print(f"| {name} | {hours} | {r} | " + " | ".join(row) + f" | {out[pooled, 'both', 0]:.2f} |")
    cells = run_cells(rng, hdit_cell, sorted({(count, seeds) for _, count, seeds, _ in HDIT_OPTIONS}, key=str))
    classes = {n: [i for i, sw in enumerate(SWEEPS.values()) if len(sw.xs) == n] for n in (3, 4)}
    print(f"\nHDiT, nine sweeps through the shipped path: {OPTION_DRAWS} draws per cell; a class's rate is the mean "
          "over its sweeps, sizes at +τ / −τ, its half-widths assuming independent draws per sweep. The nine sweeps "
          "are drawn independently (P(all nine) multiplies them) while the real ones share the proxy runs (x = 0); pooled rows "
          "pool one residual variance over the nine\n")
    print("| option | +GPU-h | r | six 3-condition sweeps: power | size | three 4-condition sweeps: power | size "
          "| P(all nine) |")
    print("|---|---|---|---|---|---|---|---|")
    for name, count, seeds, pooled in HDIT_OPTIONS:
        cost = hdit_added_hours(count, seeds)
        for r in OPTION_RATIOS:
            out = cells[r, (count, seeds)]
            row = [f"{np.mean([out[pooled, 0][i] for i in members]):.2f} | " + " / ".join(
                rate_text(np.mean([out[pooled, s][i] for i in members]), OPTION_DRAWS * len(members), True) for s in (1, -1))
                for members in classes.values()]
            print(f"| {name} | {cost[0]:.0f} / {cost[1]:.0f} | {r} | " + " | ".join(row)
                  + f" | {out[pooled, 0][-1]:.2g} |")


def main(seed=0):
    rng = np.random.default_rng(seed)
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--options", action="store_true", help="the power options report instead of the default run")
    parser.add_argument("--seed", type=int, default=0, help="the default run's seed (an independent rerun)")
    args = parser.parse_args()
    if args.options:
        options_report(np.random.default_rng(args.seed))
    else:
        main(args.seed)
